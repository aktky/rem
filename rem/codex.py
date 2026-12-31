from __future__ import annotations

import json
from typing import Any


def side_parent(payload: dict[str, Any]) -> str | None:
    if payload.get("attached_thread") is not True or payload.get("parent_thread_id"):
        return None
    parent = payload.get("forked_from_id")
    if not isinstance(parent, str) or not parent.strip() or parent == payload.get("id"):
        return None
    return parent


def is_side_instruction(payload: dict[str, Any], parent_session_id: str) -> bool:
    if not parent_session_id or payload.get("type") != "message" or payload.get("role") != "user":
        return False
    metadata = payload.get("internal_chat_message_metadata_passthrough")
    if not isinstance(metadata, dict) or metadata.get("content_item_kinds") != ["unknown"]:
        return False
    content = payload.get("content")
    if not isinstance(content, list) or len(content) != 1 or not isinstance(content[0], dict):
        return False
    text = content[0].get("text")
    if content[0].get("type") != "input_text" or not isinstance(text, str):
        return False
    if not text.startswith("Side conversation boundary.\n") or not text.endswith(
        "authorization in this side conversation."
    ):
        return False
    parent_line = text.partition("\nParent chat: ")[2].partition("\n")[0]
    try:
        parent = json.loads(parent_line)
    except json.JSONDecodeError:
        return False
    return isinstance(parent, dict) and parent.get("threadId") == parent_session_id
