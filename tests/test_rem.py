from __future__ import annotations

import io
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing, redirect_stdout
from pathlib import Path

from rem.capture import DEFAULT_TOOL_CAP_BYTES, run_capture, sanitize_raw_obj
from rem.cli import main
from rem.index import open_readonly, rebuild_index
from rem.memory import build_brief, compare_recipes, compile_memory, select_candidates
from rem.queries import query_now, query_recall, query_show, query_status, query_why, wrap_rem_view
from rem.sync import pull_sot, push_sot
from rem.zstd_io import iter_jsonl_zst, write_jsonl_zst


class RemTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.fake_home = self.root / "home"
        self.sot_dir = self.root / "rem" / "sot"
        self.state_dir = self.root / "rem" / "state"
        self.db_path = self.root / "rem" / "cache" / "index.sqlite"
        self.remote_dir = self.root / "r2_remote"
        self.fake_home.mkdir(parents=True)

    def _write_lines(self, path: Path, objs: list[dict]) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "\n".join(json.dumps(o, ensure_ascii=False) for o in objs) + "\n",
            encoding="utf-8",
        )
        return path

    def _agy_transcript(self, cid: str) -> Path:
        return self._write_lines(
            self.fake_home / ".gemini/antigravity-cli/brain" / cid / ".system_generated/logs/transcript.jsonl",
            [{"type": "USER_INPUT", "content": f"<USER_REQUEST>{cid}</USER_REQUEST>"}],
        )

    def _agy_db(self, app: str) -> sqlite3.Connection:
        path = self.fake_home / ".gemini" / app / "conversation_summaries.db"
        path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(path, isolation_level=None)
        self.addCleanup(db.close)
        db.execute(
            "CREATE TABLE conversation_summaries (conversation_id TEXT, title TEXT, "
            "workspace_uris TEXT, nesting_depth INTEGER, parent_conversation_id TEXT)"
        )
        return db

    def _capture_rows(self) -> list[dict]:
        cap = run_capture(
            sot_dir=self.sot_dir,
            state_dir=self.state_dir,
            home_dir=self.fake_home,
            host="laptop",
            include_repos=False,
        )
        if not cap.pack_path:
            return []
        return [r for r in iter_jsonl_zst(Path(cap.pack_path)) if "raw" in r]

    def test_agy_print_is_excluded_even_with_a_matching_legacy_summary(self) -> None:
        for cid in ("orphan", "interactive", "print", "child"):
            self._agy_transcript(cid)
        cwd = json.dumps(["file:///Users/alice/src/project"])
        cli = self._agy_db("antigravity-cli")
        cli.execute("ALTER TABLE conversation_summaries ADD COLUMN non_top_level NUMERIC")
        cli.executemany(
            "INSERT INTO conversation_summaries VALUES (?, '', ?, 0, ?, ?)",
            [("interactive", cwd, "", 0), ("print", cwd, "", 1), ("child", cwd, "interactive", 0)],
        )
        legacy = self._agy_db("antigravity")
        legacy.execute("INSERT INTO conversation_summaries VALUES ('print', '', ?, 0, '')", (cwd,))

        rows = self._capture_rows()
        self.assertEqual([r["s"] for r in rows], ["interactive"])
        self.assertEqual(rows[0]["meta"]["cwd"], "/Users/alice/src/project")
        self.assertEqual(self._capture_rows(), [])

    def test_agy_waits_for_cli_metadata_without_advancing_the_transcript(self) -> None:
        path = self._agy_transcript("interactive")
        self._agy_transcript("print")
        self.assertEqual(self._capture_rows(), [])
        db = self._agy_db("antigravity-cli")
        db.execute("INSERT INTO conversation_summaries VALUES ('print', '', '[]', 0, '')")
        self.assertEqual(self._capture_rows(), [])
        db.execute("ALTER TABLE conversation_summaries ADD COLUMN non_top_level NUMERIC")
        self.assertEqual(self._capture_rows(), [])
        db.execute("UPDATE conversation_summaries SET non_top_level = 1")
        self.assertEqual(self._capture_rows(), [])
        db.execute("INSERT INTO conversation_summaries VALUES ('interactive', '', '[]', 0, '', 0)")
        self.assertEqual([(r["s"], r["n"]) for r in self._capture_rows()], [("interactive", 1)])

        with path.open("a") as transcript:
            transcript.write(json.dumps({"type": "PLANNER_RESPONSE", "content": "done"}) + "\n")
        db.execute("ALTER TABLE conversation_summaries RENAME TO unavailable")
        self.assertEqual(self._capture_rows(), [])
        db.execute("ALTER TABLE unavailable RENAME TO conversation_summaries")
        self.assertEqual([(r["s"], r["n"]) for r in self._capture_rows()], [("interactive", 2)])
        self.assertEqual(self._capture_rows(), [])

    def test_claude_backfill_and_search_on_another_host(self) -> None:
        project = self.fake_home / ".claude/projects/repo"
        main_turn = {"type": "user", "sessionId": "main", "message": {"content": "設計 parentonly"}}
        self._write_lines(project / "main.jsonl", [main_turn])
        self._write_lines(project / "empty.jsonl", [main_turn])
        self._write_lines(project / "child.jsonl", [
            main_turn,
            {"type": "user", "sessionId": "child", "queueTranscriptOnly": True,
             "origin": {"kind": "task-notification"}, "message": {"content": "automaticnotification"}},
            {"type": "user", "sessionId": "child", "message": {"content": "設計 sidequestion"}},
            {"type": "assistant", "sessionId": "child", "message": {"content": [{"type": "text", "text": "answer"}]}},
        ])
        self._capture_rows()
        old = next(self.sot_dir.rglob("*.jsonl.zst"))
        before = old.read_bytes()
        catalog = self.fake_home / "Library/Application Support/Claude/claude-code-sessions/team/user"
        catalog.mkdir(parents=True)
        for sid in ("child", "empty"):
            (catalog / f"{sid}.json").write_text(json.dumps({
                "cliSessionId": sid, "spawnedFrom": {"btw": True, "sideSession": True, "userFork": True}
            }))
        self.assertEqual([r["n"] for r in self._capture_rows()], [0, 0])
        self.assertEqual(old.read_bytes(), before)
        self.assertEqual(self._capture_rows(), [])
        push_sot(sot_dir=self.sot_dir, state_dir=self.state_dir, remote=str(self.remote_dir), host="laptop")
        other = self.root / "second"
        pull_sot(sot_dir=other / "sot", remote=str(self.remote_dir))
        index = other / "cache/index.sqlite"
        rebuild_index(sot_dir=other / "sot", db_path=index)
        with closing(open_readonly(index)) as conn:
            self.assertEqual(len(query_recall(conn, "設計")), 2)
            self.assertEqual(len(query_recall(conn, "parentonly")), 1)
            self.assertEqual(query_recall(conn, "automaticnotification"), [])
            self.assertIsNone(query_show(conn, "laptop:claude:empty"))
            parent = query_show(conn, "laptop:claude:main")
            self.assertEqual(parent["side_chat_ids"], ["laptop:claude:child"])
            child = query_show(conn, parent["side_chat_ids"][0])
            self.assertEqual(child["parent_episode_id"], parent["episode_id"])
            self.assertEqual([t["text"] for t in child["turns"]], ["設計 sidequestion", "answer"])
        out = io.StringIO()
        with redirect_stdout(out):
            main(["--home", str(other), "recall", "設計", "--side", "--json"])
        hit, = json.loads(out.getvalue())["hits"]
        self.assertEqual(hit["title"], "設計 sidequestion")
        self.assertTrue(hit["is_side_chat"])
        self.assertEqual(hit["parent_episode_id"], "laptop:claude:main")

    def test_codex_ignores_empty_side_until_a_user_message_arrives(self) -> None:
        folder = self.fake_home / ".codex/sessions"
        meta = {"type": "session_meta", "payload": {"id": "child", "attached_thread": True, "forked_from_id": "main"}}
        text = 'Side conversation boundary.\nParent chat: {"threadId":"main"}\nauthorization in this side conversation.'
        system = {"type": "response_item", "payload": {
            "role": "user", "type": "message",
            "internal_chat_message_metadata_passthrough": {"content_item_kinds": ["unknown"]},
            "content": [{"type": "input_text", "text": text}],
        }}
        path = self._write_lines(folder / "child.jsonl", [meta])
        self.assertEqual(self._capture_rows(), [])
        self._write_lines(path, [meta, system])
        self._capture_rows()
        rebuild_index(sot_dir=self.sot_dir, db_path=self.db_path)
        with closing(open_readonly(self.db_path)) as conn:
            self.assertIsNone(query_show(conn, "child"))
        user = {"type": "response_item", "payload": {"role": "user", "type": "message", "content": "realquestion"}}
        self._write_lines(path, [meta, system, user])
        self._capture_rows()
        rebuild_index(sot_dir=self.sot_dir, db_path=self.db_path)
        with closing(open_readonly(self.db_path)) as conn:
            self.assertEqual(query_recall(conn, "boundary"), [])
            hit, = query_recall(conn, "realquestion", side=True)
            self.assertEqual(hit["title"], "realquestion")
            self.assertEqual(hit["parent_episode_id"], "laptop:codex:main")

    def test_codex_database_only_side_discovery_after_history_capture(self) -> None:
        folder = self.fake_home / ".codex"
        folder.mkdir()
        with closing(sqlite3.connect(folder / "thread_history_1.sqlite", isolation_level=None)) as db:
            db.execute("CREATE TABLE thread_items(thread_id, created_at_ms, item_type, item_json, rollout_ordinal)")
            db.execute("INSERT INTO thread_items VALUES ('side', 1000, 'userMessage', ?, 1)",
                       (json.dumps({"content": "databasequestion"}),))
        with closing(sqlite3.connect(folder / "state_5.sqlite", isolation_level=None)) as db:
            db.execute("CREATE TABLE threads(id, originator, source, cwd, title, created_at, updated_at)")
            db.execute("INSERT INTO threads VALUES ('side', 'desktop', 'vscode', null, null, 1, 1)")
            self.assertEqual([r["n"] for r in self._capture_rows()], [1])
            db.execute("ALTER TABLE threads ADD COLUMN attached_thread_parent_id TEXT")
            db.execute("UPDATE threads SET attached_thread_parent_id = 'main'")
        self.assertEqual([r["n"] for r in self._capture_rows()], [0])
        self.assertEqual(self._capture_rows(), [])
        rebuild_index(sot_dir=self.sot_dir, db_path=self.db_path)
        with closing(open_readonly(self.db_path)) as conn:
            hit, = query_recall(conn, "databasequestion", side=True)
            self.assertEqual(hit["parent_episode_id"], "laptop:codex:main")
        self._write_lines(folder / "sessions/side.jsonl", [
            {"type": "session_meta", "payload": {"id": "side"}},
            {"type": "response_item", "payload": {"type": "message", "role": "user", "content": "databasequestion"}},
            {"type": "response_item", "payload": {"type": "message", "role": "assistant", "content": "lateranswer"}},
        ])
        self._capture_rows()
        rebuild_index(sot_dir=self.sot_dir, db_path=self.db_path)
        with closing(open_readonly(self.db_path)) as conn:
            self.assertEqual(len(query_recall(conn, "databasequestion")), 1)
            hit, = query_recall(conn, "lateranswer", side=True)
            self.assertEqual(hit["parent_episode_id"], "laptop:codex:main")

    def test_sanitizer_lifts_media_opaque_and_caps_tool_only(self) -> None:
        long_user = "a" * 25000
        long_tool = "x" * 20000
        rem_view_tool = wrap_rem_view("recall", "y" * 15000)
        fake_png = "data:image/png;base64," + ("A" * 3000)
        fake_sig = "B" * 512

        rec = {
            "type": "user",
            "toolUseResult": {"duplicate": "drop me"},
            "signature": fake_sig,
            "message": {
                "content": [
                    {"type": "text", "text": long_user},
                    {"type": "image", "data": fake_png},
                    {"type": "tool_result", "content": long_tool},
                    {"type": "tool_result", "content": rem_view_tool},
                ]
            },
        }
        cleaned = sanitize_raw_obj(rec, tool_cap_bytes=DEFAULT_TOOL_CAP_BYTES)
        self.assertNotIn("toolUseResult", cleaned)
        self.assertEqual(cleaned["signature"]["_omitted"], "opaque")
        blocks = cleaned["message"]["content"]
        self.assertEqual(blocks[0]["text"], long_user)
        self.assertEqual(blocks[1]["data"]["_omitted"], "media")
        self.assertIn("[omitted ", blocks[2]["content"])
        self.assertLess(len(blocks[2]["content"]), 10000)
        self.assertEqual(blocks[3]["content"], rem_view_tool)

    def test_human_only_capture_across_4_agents_and_rebuild_queries(self) -> None:
        self._write_lines(
            self.fake_home / ".claude/projects/rem/human1.jsonl",
            [
                {
                    "type": "user",
                    "cwd": "/Users/alice/src/github.com/alice/rem",
                    "timestamp": "2026-12-27T01:00:00Z",
                    "message": {
                        "content": [
                            {"type": "text", "text": "Review the 設計 doc.\n" + wrap_rem_view("recall", "secret_echo_token")}
                        ]
                    },
                },
                {"type": "file-history-snapshot", "snapshot": {"big": "ignored"}},
                {
                    "type": "assistant",
                    "timestamp": "2026-12-27T01:01:00Z",
                    "message": {
                        "content": [
                            {"type": "text", "text": "Using direct R2 for the 設計 layout."},
                            {
                                "type": "tool_use",
                                "name": "Edit",
                                "input": {"file_path": "/Users/alice/src/github.com/alice/rem/rem/capture.py"},
                            },
                        ]
                    },
                },
            ],
        )
        self._write_lines(
            self.fake_home / ".claude/projects/rem/headless1.jsonl",
            [
                {
                    "type": "user",
                    "entrypoint": "sdk-cli",
                    "timestamp": "2026-12-27T01:05:00Z",
                    "message": {"content": "headless_should_not_appear"},
                }
            ],
        )
        self._write_lines(
            self.fake_home / ".claude/projects/rem/subagents/agent-1.jsonl",
            [
                {
                    "type": "user",
                    "isSidechain": True,
                    "timestamp": "2026-12-27T01:06:00Z",
                    "message": {"content": "subagent_should_not_appear"},
                }
            ],
        )

        codex_zst = self.fake_home / ".codex/archived_sessions/rollout-1.jsonl.zst"
        write_jsonl_zst(
            codex_zst,
            [
                {
                    "type": "session_meta",
                    "timestamp": "2026-12-27T02:00:00Z",
                    "payload": {"id": "codex-h1", "cwd": "/Users/alice/src/github.com/alice/home", "originator": "codex_cli_rs"},
                },
                {
                    "type": "response_item",
                    "timestamp": "2026-12-27T02:00:05Z",
                    "payload": {
                        "type": "message",
                        "role": "user",
                        "content": [{"type": "input_text", "text": "Run the synccheck benchmark in Codex"}],
                    },
                },
                {
                    "type": "response_item",
                    "timestamp": "2026-12-27T02:00:10Z",
                    "payload": {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "Finished running the synccheck benchmark."}],
                    },
                },
            ],
        )
        self._write_lines(
            self.fake_home / ".codex/sessions/rollout-exec.jsonl",
            [
                {
                    "type": "session_meta",
                    "payload": {"id": "codex-e1", "originator": "codex_exec", "source": "exec"},
                },
                {
                    "type": "response_item",
                    "payload": {"type": "message", "role": "user", "content": "exec_skip_me"},
                },
            ],
        )

        g_hum = self.fake_home / ".grok/sessions/%2FUsers%2Falice%2Fsrc%2Fgithub.com%2Falice%2Fdotfiles/g1"
        self._write_lines(g_hum / "chat_history.jsonl", [{"type": "user", "content": "Check R2 feedback on X"}, {"type": "assistant", "content": "Checked."}])
        (g_hum / "summary.json").write_text(json.dumps({"session_kind": "interactive", "created_at": "2026-12-27T03:00:00Z"}))
        g_hl = self.fake_home / ".grok/sessions/x/g2"
        self._write_lines(g_hl / "chat_history.jsonl", [{"type": "user", "content": "grok_headless_skip"}])
        (g_hl / "summary.json").write_text(json.dumps({"session_kind": "headless"}))

        conn = self._agy_db("antigravity")
        conn.execute(
            "INSERT INTO conversation_summaries VALUES (?, ?, ?, ?, ?)",
            ("conv-human", "R2 Layout", json.dumps(["file:///Users/alice/src/github.com/alice/rem"]), 0, None),
        )
        conn.execute(
            "INSERT INTO conversation_summaries VALUES (?, ?, ?, ?, ?)",
            ("conv-sub", "Sub", json.dumps(["file:///Users/alice/src/github.com/alice/rem"]), 1, "conv-human"),
        )

        self._write_lines(
            self.fake_home / ".gemini/antigravity/brain/conv-human/.system_generated/logs/transcript.jsonl",
            [
                {"type": "USER_INPUT", "created_at": "2026-12-27T04:00:00Z", "content": "<USER_REQUEST>Draw the architecture diagram</USER_REQUEST>"},
                {"type": "PLANNER_RESPONSE", "created_at": "2026-12-27T04:01:00Z", "content": "Created the diagram."},
            ],
        )
        self._write_lines(
            self.fake_home / ".gemini/antigravity/brain/conv-sub/.system_generated/logs/transcript.jsonl",
            [{"type": "USER_INPUT", "created_at": "2026-12-27T04:02:00Z", "content": "<USER_REQUEST>agy_sub_skip</USER_REQUEST>"}],
        )

        cap = run_capture(
            sot_dir=self.sot_dir,
            state_dir=self.state_dir,
            home_dir=self.fake_home,
            host="laptop",
            include_repos=True,
        )
        self.assertEqual(cap.sessions_captured, 4)
        self.assertGreaterEqual(cap.sessions_skipped_non_human, 4)
        self.assertIsNotNone(cap.pack_path)
        self.assertIn("/laptop/", cap.pack_path)

        cap2 = run_capture(
            sot_dir=self.sot_dir,
            state_dir=self.state_dir,
            home_dir=self.fake_home,
            host="laptop",
            include_repos=False,
        )
        self.assertEqual(cap2.records_written, 0)
        self.assertIsNone(cap2.pack_path)

        push_res = push_sot(
            sot_dir=self.sot_dir,
            state_dir=self.state_dir,
            remote=str(self.remote_dir),
            host="laptop",
        )
        self.assertEqual(push_res.files_transferred, 1)

        machine_b_sot = self.root / "machine_b" / "sot"
        machine_b_db = self.root / "machine_b" / "cache" / "index.sqlite"
        pull_res = pull_sot(sot_dir=machine_b_sot, remote=str(self.remote_dir))
        self.assertEqual(pull_res.files_transferred, push_res.files_transferred)

        rb = rebuild_index(sot_dir=machine_b_sot, db_path=machine_b_db, primary_owner="alice")
        self.assertEqual(rb.sessions, 4)
        self.assertEqual(rb.file_events, 1)

        ro = open_readonly(machine_b_db)
        try:
            hits_2c = query_recall(ro, "設計")
            self.assertEqual(len(hits_2c), 2)
            hits_r2 = query_recall(ro, "R2")
            self.assertGreaterEqual(len(hits_r2), 2)

            hits_3c = query_recall(ro, "synccheck")
            self.assertEqual(len(hits_3c), 2)

            self.assertEqual(query_recall(ro, "secret_echo_token"), [])
            self.assertEqual(query_recall(ro, "headless_should_not_appear"), [])
            self.assertEqual(query_recall(ro, "subagent_should_not_appear"), [])
            self.assertEqual(query_recall(ro, "exec_skip_me"), [])
            self.assertEqual(query_recall(ro, "grok_headless_skip"), [])
            self.assertEqual(query_recall(ro, "agy_sub_skip"), [])

            why = query_why(ro, "rem/capture.py")
            self.assertEqual(len(why["hits"]), 1)
            self.assertIn("Review the 設計 doc", why["hits"][0]["user_context"])

            now = query_now(ro, cwd="/Users/alice/src/github.com/alice/rem", hours=720, primary_owner="alice")
            self.assertEqual(now["project"], "rem")
            self.assertEqual(len(now["sessions"]), 2)
            st = query_status(ro)
            self.assertTrue(any(r["project"] == "rem" for r in st))
            shown = query_show(ro, "laptop:claude:human1")
            self.assertIsNotNone(shown)
            self.assertEqual(len(shown["turns"]), 2)
        finally:
            ro.close()

    def test_stage1_and_stage2_memory_compilation_and_citation_guard(self) -> None:
        self._write_lines(
            self.fake_home / ".claude/projects/rem/s1.jsonl",
            [
                {
                    "type": "user",
                    "cwd": "/Users/alice/src/github.com/alice/rem",
                    "timestamp": "2026-12-27T01:00:00Z",
                    "message": {"content": "Should we put a Worker in front of R2?"},
                },
                {
                    "type": "assistant",
                    "timestamp": "2026-12-27T01:01:00Z",
                    "message": {"content": [{"type": "text", "text": "I recommend adding a Worker gateway."}]},
                },
                {
                    "type": "user",
                    "timestamp": "2026-12-27T01:02:00Z",
                    "message": {"content": "No, that is too complex. Use R2 directly instead."},
                },
            ],
        )
        run_capture(sot_dir=self.sot_dir, state_dir=self.state_dir, home_dir=self.fake_home, host="laptop", include_repos=False)
        rebuild_index(sot_dir=self.sot_dir, db_path=self.db_path, primary_owner="alice")

        ro = open_readonly(self.db_path)
        try:
            cands = select_candidates(ro, days=30)
            self.assertEqual(len(cands), 1)
            self.assertEqual(cands[0].friction_turns, (2,))

            calls = 0

            def fake_llm(model: str, sys_p: str, usr_p: str) -> str:
                nonlocal calls
                calls += 1
                return json.dumps(
                    {
                        "goal": "Pick a minimal R2 storage design",
                        "decisions": ["Use R2 directly with rclone crypt"],
                        "rejected": ["Cloudflare Worker gateway rejected as unnecessary"],
                        "open_threads": ["Configure rclone crypt"],
                        "moments": [
                            {"turn_index": 2, "kind": "friction", "quote": "No, that is too complex.", "why": "Rejected unnecessary middleware"},
                            {"turn_index": 1, "kind": "friction", "quote": "I recommend adding a Worker", "why": "Assistant quote must be dropped"},
                            {"turn_index": 2, "kind": "friction", "quote": "Fabricated quote not in transcript", "why": "Hallucination must be dropped"},
                        ],
                        "agent_mistakes": [
                            {"turn_index": 2, "quote": "No, that is too complex.", "pattern": "Unnecessary middleware proposal", "rule_hint": "Propose the minimal setup first"}
                        ],
                    },
                    ensure_ascii=False,
                )

            views = self.root / "rem" / "views"
            st1 = compile_memory(ro, views_dir=views, recipe="default", model="mock", llm_caller=fake_llm, days=30)
            self.assertEqual(st1["compiled_new"], 1)
            self.assertEqual(st1["verified_moments_new"], 1)
            self.assertEqual(st1["dropped_unverified_moments"], 2)
            self.assertEqual(calls, 1)

            st2 = compile_memory(ro, views_dir=views, recipe="default", model="mock", llm_caller=fake_llm, days=30)
            self.assertEqual(st2["cache_hits"], 1)
            self.assertEqual(calls, 1)

            brief = build_brief(ro, views_dir=views, cwd="/Users/alice/src/github.com/alice/rem", recipe="default", primary_owner="alice")
            self.assertIn('<rem-view cmd="brief">', brief)
            self.assertIn("Cloudflare Worker gateway rejected as unnecessary", brief)

            compile_memory(ro, views_dir=views, recipe="alt", model="mock", llm_caller=fake_llm, days=30, from_scratch=True)
            cmp = compare_recipes(views, "default", "alt")
            self.assertEqual(cmp["default"]["cards"], 1)
            self.assertEqual(cmp["alt"]["moments"], 1)
        finally:
            ro.close()

    def test_push_daily_fuse_blocks_excess(self) -> None:
        (self.sot_dir / "laptop" / "2026" / "12").mkdir(parents=True)
        for i in range(5):
            (self.sot_dir / "laptop" / "2026" / "12" / f"p{i}.jsonl.zst").write_bytes(b"abc")
        with self.assertRaises(RuntimeError):
            push_sot(
                sot_dir=self.sot_dir,
                state_dir=self.state_dir,
                remote=str(self.remote_dir),
                host="laptop",
                daily_max_files=3,
            )


if __name__ == "__main__":
    unittest.main()
