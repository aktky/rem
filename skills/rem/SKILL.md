---
name: rem
description: Query cross-agent human session history and rebuildable project memory (Claude Code, Codex, Grok, Antigravity) synced with object storage. Use for cross-agent handoff, recall, file provenance, or project briefs.
---

# rem

Query past human sessions across `claude`, `codex`, `grok`, and `agy` via CLI. Outputs are wrapped in `<rem-view>` tags so they do not pollute future index rebuilds.

- Project brief (recent handoff and compiled decisions or rejected approaches): `rem brief --cwd "$PWD"`
- Recent cross-agent handoff: `rem now --cwd "$PWD"`
- Full-text search (supports 1-2 character CJK and ASCII): `rem recall "<query>"`
- Search saved side chats with `rem recall "<query>" --side`. Follow the parent or child episode IDs with `rem show <episode_id>`.
- File provenance (conversations and commits behind a file): `rem why <path>`
- Project activity overview: `rem status`
- Verbatim session turns: `rem show <episode_id> --turns 0-20`
