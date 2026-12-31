# rem

`rem` archives raw coding-agent session logs to cheap object storage and builds a disposable local memory index that survives switching between tools.

It collects interactive human sessions from Claude Code, Codex, Grok CLI, and Antigravity across multiple machines. It stores compressed, client-encrypted log packs in Cloudflare R2 or any `rclone` remote, then rebuilds a local SQLite search index and optional LLM summaries from scratch at any time.

## Design

`rem` separates permanent source data from derived memory.

1. **Immutable source of truth in object storage.** Each machine appends human-only session packs under `<host>/<YYYY>/<MM>/<timestamp>-<seq>.jsonl.zst`. Subagent and headless runs (`claude -p`, `codex exec`, `grok -p`, `agy -p`) are excluded. Each record keeps the original JSON line from the coding agent, except that base64 media, opaque encrypted reasoning blobs, and tool outputs larger than 8 KB are replaced with size and SHA-256 summaries. Human user messages are never truncated. Known secret patterns are redacted before write, and `rclone crypt` encrypts file contents before upload.
2. **Disposable local memory.** Everything under `~/.local/share/rem/cache/` and `~/.local/share/rem/views/` can be deleted and rebuilt from the log packs. Agent-specific parsing lives in the local projection layer, so parser fixes apply to all historical logs on the next `rem rebuild`.
3. **No self-reinforcement.** Every CLI query wraps its output in `<rem-view>` tags. The local projection strips `<rem-view>` blocks before indexing so past memory outputs do not re-enter search or future memory compilation.

For Antigravity, `rem` checks each transcript against its own app’s conversation database. If the database or conversation row is unavailable, `rem` retries on the next capture. Antigravity CLI also needs the `non_top_level` field to distinguish `agy -p` from an interactive session. Older CLI versions without that field leave sessions pending.

## Side chats

`rem recall` includes saved side chats from Antigravity Desktop, Claude Code Desktop on macOS, and ChatGPT Work (Codex). Use `--side` to search only side chats.

```sh
rem recall "retry" --side
rem recall "retry" --side --harness agy --role user
rem show <episode_id>
```

Each side chat has its own episode ID. `rem show` lists the parent ID on a side chat and the side chat IDs on the parent. The index skips copied Claude history, generated Codex instructions, and empty side chats.

After an upgrade, run `rem sync` on each machine that holds the original chats. It appends missing links when the local app still has the required records. It leaves existing packs unchanged. Other machines can rebuild the links from the packs with `rem pull` and `rem rebuild`.

## Storage layout

Object storage (for example, a private Cloudflare R2 bucket on the 10 GB free tier) holds one flat tree per machine:

```text
<bucket>/
	laptop/
		2026/
			12/
				20261227T052006Z-000001.jsonl.zst.bin
				20261227T054916Z-000002.jsonl.zst.bin
	workstation/
		2026/
			12/
				20261227T062741Z-000001.jsonl.zst.bin
```

With `rclone crypt` configured with `filename_encryption = off` and `directory_name_encryption = false`, paths stay readable in the bucket dashboard while file contents remain encrypted on the client side.

The local working directory defaults to `~/.local/share/rem`:

- `sot/` holds the local mirror of `<host>/<YYYY>/<MM>/*.jsonl.zst` packs.
- `cache/index.sqlite` holds the disposable SQLite database with a compact trigram FTS5 index (`detail='none'`), session metadata, and file edit events.
- `views/<recipe>/` holds optional LLM-compiled session cards, project notes, and rule candidates.
- `state/` holds incremental capture cursors, upload counters, and `capture.lock`.

## Requirements

- Python 3.14 or later (uses standard-library `compression.zstd`), or Python 3.11+ with the `zstd` CLI on `PATH`.
- `rclone` for encrypted sync to Cloudflare R2 or any S3-compatible bucket.
- No third-party Python packages.

## Quick start

1. Create a private Cloudflare R2 bucket (Standard class for the 10 GB free tier) and an API token scoped to that bucket with **Object Read & Write** permissions.
2. Install `rclone` and configure an encrypted remote over the bucket:

```sh
brew install rclone

rclone config create r2 s3 \
	provider=Cloudflare \
	access_key_id="$R2_ACCESS_KEY_ID" \
	secret_access_key="$R2_SECRET_ACCESS_KEY" \
	endpoint="https://<account-id>.r2.cloudflarestorage.com" \
	acl=private \
	no_check_bucket=true

rclone config create r2-crypt crypt \
	remote="r2:<bucket-name>" \
	filename_encryption=off \
	directory_name_encryption=false \
	password="$(openssl rand -base64 32)" \
	password2="$(openssl rand -base64 32)"
```

Store the generated `password` and `password2` values in a password manager before continuing.

3. Configure `rem` to use the remote (optionally set `owner` to strip your GitHub username prefix from owned repository names):

```sh
mkdir -p ~/.config/rem
printf '{"remote": "r2-crypt:", "owner": "<github-username>"}\n' > ~/.config/rem/config.json
```

4. Link the CLI, agent skill, and macOS `launchd` 15-minute sync timer:

```sh
./scripts/install --apply
```

5. Run an initial capture, push, pull, and rebuild, then check your setup:

```sh
rem sync
rem doctor
```

## Commands

Sync and maintenance commands:

```sh
rem capture               # Capture new human sessions into local sot/ packs
rem push                  # Append-only upload of this host's packs to the remote
rem pull                  # Download all hosts' packs from the remote
rem rebuild               # Rebuild cache/index.sqlite from scratch
rem sync                  # Run capture, push, pull, and rebuild
rem doctor                # Check storage usage, rclone, zstd, and retention settings
```

Query commands (zero LLM calls):

```sh
rem now --cwd "$PWD"      # Show recent cross-agent handoff, touched files, and git status
rem recall "search term"  # Full-text search across all agents (supports 1-2 char CJK)
rem why path/to/file      # Trace conversations and git commits that edited a file
rem status                # Show project activity by human touch days
rem show <episode_id>     # Print verbatim turns from a session
```

Optional LLM memory commands:

```sh
rem candidates --days 30         # Filter high-signal sessions and estimate token count
rem compile --recipe default     # Build cached session cards and project Markdown notes
rem brief --cwd "$PWD"           # Print recent handoff plus compiled project notes
rem compare default alt          # Compare two compiled memory recipes side by side
```

`rem compile` calls an OpenAI-compatible HTTP endpoint (`--llm-url`, default `http://127.0.0.1:8080/v1`) or a headless CLI (`--model cli:claude`, `cli:codex`, or `cli:grok`). Every extracted friction quote is checked verbatim against a `role='user'` turn in `index.sqlite` and dropped if it does not match.

## Development

Run the test suite with the standard library test runner:

```sh
python3 -m unittest discover -s tests -v
```

## License

MIT. See [LICENSE](LICENSE).
