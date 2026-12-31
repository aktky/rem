from __future__ import annotations

import unittest

from rem.codex import is_side_instruction, side_parent


class CodexSideTests(unittest.TestCase):
    def test_only_attached_forks_have_side_parents(self) -> None:
        meta = {"id": "child", "attached_thread": True, "forked_from_id": "parent"}
        self.assertEqual(side_parent(meta), "parent")
        for change in (
            {"attached_thread": False},
            {"attached_thread": "true"},
            {"forked_from_id": " "},
            {"forked_from_id": "child"},
            {"forked_from_id": None},
            {"parent_thread_id": "agent"},
        ):
            with self.subTest(change=change):
                self.assertIsNone(side_parent(meta | change))

    def test_only_generated_boundary_for_this_parent_is_hidden(self) -> None:
        text = (
            "Side conversation boundary.\n\n"
            'Parent chat: {"hostId":"local","threadId":"parent"}\n'
            "Example authorization in this side conversation."
        )
        block = {"type": "input_text", "text": text}
        metadata = "internal_chat_message_metadata_passthrough"
        payload = {
            "type": "message",
            "role": "user",
            metadata: {"content_item_kinds": ["unknown"]},
            "content": [block],
        }
        self.assertTrue(is_side_instruction(payload, "parent"))
        self.assertFalse(is_side_instruction(payload, "par"))
        for change in (
            {"role": "assistant"},
            {metadata: None},
            {metadata: {"content_item_kinds": ["inputText"]}},
            {"content": [block, {"type": "input_text", "text": "My question"}]},
            {"content": [block | {"text": text + "\nMy question"}]},
            {"content": [block | {"text": "What is this?\n" + text}]},
            {"content": [block | {"text": text.replace("threadId", "other")}]},
            {"content": [block | {"text": text.replace("{", "")}]},
        ):
            with self.subTest(change=change):
                self.assertFalse(is_side_instruction(payload | change, "parent"))
