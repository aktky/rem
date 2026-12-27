# rem

Read `README.md` before making changes.

## Rules

- Keep personal logs, source packs, and local SQLite caches outside this repository (default `~/.local/share/rem/`). Never commit personal session data, keys, or secrets.
- Keep Layer 1 (`sot/<host>/<YYYY>/<MM>/*.jsonl.zst`) separate from Layer 2 (`cache/index.sqlite` and `views/`). Layer 2 must stay disposable and rebuildable from Layer 1.
- Capture human sessions only. Exclude subagent and headless runs from `sot/`. Never truncate human user turns.
- Wrap CLI query output in `<rem-view>` tags, and strip `<rem-view>` blocks during Layer 2 projection so past outputs do not re-enter search or memory compilation.
- Keep `rem/` and `tests/` strictly Python 3 standard library only. Delegate transfer and encryption to `rclone`.
- Never run destructive sync (`rclone sync --delete`). Remote uploads must remain append-only (`rclone copy --ignore-existing`).
- Commit and push only when asked.
