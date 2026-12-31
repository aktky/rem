import json
import tempfile
import unittest
from pathlib import Path

from rem.claude import load_side_chats, side_parent


class ClaudeSideChatTests(unittest.TestCase):
    def test_desktop_maps_manual_side_chats_only(self):
        origin = {"sideSession": True, "userFork": True, "btw": True, "sessionId": "main"}
        rows = [
            {"sessionId": "main", "cliSessionId": "current", "lastActivityAt": 20},
            {"sessionId": "main", "cliSessionId": "previous", "lastActivityAt": 10},
            {"cliSessionId": "child", "spawnedFrom": origin},
            {"cliSessionId": "orphan", "spawnedFrom": dict(origin, sessionId="gone")},
            {"cliSessionId": "auto", "spawnedFrom": {"sideSession": True}},
            {"cliSessionId": "fork", "spawnedFrom": dict(origin, btw=False)},
            {"cliSessionId": "task", "spawnedFrom": dict(origin, userFork=False)},
        ]
        with tempfile.TemporaryDirectory() as folder:
            paths = [Path(folder) / f"{i}.json" for i in range(len(rows) + 2)]
            for path, row in zip(paths, rows):
                path.write_text(json.dumps(row))
            paths[-2].write_text("{")
            self.assertEqual(load_side_chats(paths), {"child": "current", "orphan": None})

    def test_parent_at_fork_precedes_desktop_mapping(self):
        rows = [
            (1, {"type": "user", "sessionId": "ancestor"}),
            (2, {"type": "assistant", "sessionId": "original"}),
            (3, {"type": "user", "sessionId": "child"}),
        ]
        self.assertEqual(side_parent(rows, "child", "resumed"), "original")
        self.assertEqual(side_parent(rows[:2], "child", None), "original")
        self.assertEqual(side_parent(rows[2:], "child", "mapped"), "mapped")
        self.assertIsNone(side_parent(rows[2:], "child", None))
