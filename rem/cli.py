"""CLI for rem: capture, push, pull, sync, rebuild, now, recall, why, status, show, doctor."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

from rem import __version__
from rem.capture import DEFAULT_TOOL_CAP_BYTES, default_host, run_capture
from rem.index import open_readonly, rebuild_index
from rem.memory import (
    DEFAULT_LLM_URL,
    DEFAULT_MODEL,
    DEFAULT_RECIPE,
    build_brief,
    compare_recipes,
    compile_memory,
    select_candidates,
)
from rem.queries import (
    query_now,
    query_recall,
    query_show,
    query_status,
    query_why,
    wrap_rem_view,
)
from rem.sync import compute_dir_stats, pull_sot, push_sot


def _default_base_dir() -> Path:
    env = os.environ.get("REM_HOME")
    if env:
        return Path(env).expanduser()
    return Path.home() / ".local/share/rem"


def _load_config() -> dict[str, Any]:
    cfg_path = Path(os.environ.get("REM_CONFIG", "~/.config/rem/config.json")).expanduser()
    if not cfg_path.is_file():
        return {}
    try:
        data = json.loads(cfg_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def _resolve_owner() -> str:
    env_owner = os.environ.get("REM_OWNER")
    if env_owner:
        return env_owner.strip()
    cfg = _load_config()
    if isinstance(cfg.get("owner"), str) and cfg["owner"].strip():
        return cfg["owner"].strip()
    return ""


def _resolve_remote(cli_remote: str | None) -> str:
    if cli_remote:
        return cli_remote
    env_remote = os.environ.get("REM_REMOTE")
    if env_remote:
        return env_remote
    cfg = _load_config()
    if isinstance(cfg.get("remote"), str) and cfg["remote"].strip():
        return cfg["remote"].strip()
    raise SystemExit(
        "No remote configured. Pass --remote <rclone-remote-or-path>, set REM_REMOTE, "
        "or write {\"remote\": \"r2-crypt:rem\"} to ~/.config/rem/config.json."
    )


def _sot_dir(base: Path) -> Path:
    return base / "sot"


def _state_dir(base: Path) -> Path:
    return base / "state"


def _db_path(base: Path) -> Path:
    return base / "cache" / "index.sqlite"


def _views_dir(base: Path) -> Path:
    return base / "views"


def cmd_capture(args: argparse.Namespace) -> int:
    base = Path(args.home).expanduser()
    stats = run_capture(
        sot_dir=_sot_dir(base),
        state_dir=_state_dir(base),
        host=args.host or default_host(),
        tool_cap_bytes=args.tool_cap,
        include_repos=not args.no_repos,
        primary_owner=_resolve_owner(),
        dry_run=args.dry_run,
    )
    print(json.dumps(dataclasses.asdict(stats), ensure_ascii=False, indent=2))
    return 0


def cmd_push(args: argparse.Namespace) -> int:
    base = Path(args.home).expanduser()
    remote = _resolve_remote(args.remote)
    res = push_sot(
        sot_dir=_sot_dir(base),
        state_dir=_state_dir(base),
        remote=remote,
        host=args.host or default_host(),
        force=args.force,
    )
    print(json.dumps(dataclasses.asdict(res), ensure_ascii=False, indent=2))
    return 0


def cmd_pull(args: argparse.Namespace) -> int:
    base = Path(args.home).expanduser()
    remote = _resolve_remote(args.remote)
    res = pull_sot(sot_dir=_sot_dir(base), remote=remote)
    print(json.dumps(dataclasses.asdict(res), ensure_ascii=False, indent=2))
    return 0


def cmd_rebuild(args: argparse.Namespace) -> int:
    base = Path(args.home).expanduser()
    stats = rebuild_index(sot_dir=_sot_dir(base), db_path=_db_path(base), primary_owner=_resolve_owner())
    print(json.dumps(dataclasses.asdict(stats), ensure_ascii=False, indent=2))
    return 0


def cmd_sync(args: argparse.Namespace) -> int:
    base = Path(args.home).expanduser()
    host = args.host or default_host()
    owner = _resolve_owner()
    cap = run_capture(
        sot_dir=_sot_dir(base),
        state_dir=_state_dir(base),
        host=host,
        tool_cap_bytes=args.tool_cap,
        primary_owner=owner,
    )
    out: dict[str, Any] = {"capture": dataclasses.asdict(cap)}
    remote = args.remote or os.environ.get("REM_REMOTE") or _load_config().get("remote")
    if remote and not args.local_only:
        out["push"] = dataclasses.asdict(
            push_sot(sot_dir=_sot_dir(base), state_dir=_state_dir(base), remote=remote, host=host, force=args.force)
        )
        out["pull"] = dataclasses.asdict(pull_sot(sot_dir=_sot_dir(base), remote=remote))
    out["rebuild"] = dataclasses.asdict(rebuild_index(sot_dir=_sot_dir(base), db_path=_db_path(base), primary_owner=owner))
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


def _side_label(session: dict[str, Any]) -> str:
    if not session["is_side_chat"]:
        return ""
    parent = session["parent_episode_id"]
    return f" [side of {parent}]" if parent else " [side]"


def cmd_now(args: argparse.Namespace) -> int:
    base = Path(args.home).expanduser()
    conn = open_readonly(_db_path(base))
    try:
        res = query_now(conn, cwd=args.cwd, hours=args.hours, limit=args.limit, primary_owner=_resolve_owner())
    finally:
        conn.close()
    if args.json:
        res["_rem_view"] = True
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    lines: list[str] = []
    header = f"project={res['project'] or 'all'} | window={res['hours']}h | indexed={res['indexed_through'] or '-'}"
    lines.append(header)
    if res["git_status"]:
        lines.append("git:")
        for gl in res["git_status"]:
            lines.append(f"  {gl}")
    if not res["sessions"]:
        lines.append("(no sessions found)")
    for s in res["sessions"]:
        lines.append(
            f"- [{s['harness']}/{s['host']}] {s['ended_at'][:16]} ({s['project']}) {s['episode_id']}{_side_label(s)}"
        )
        lines.append(f"  user: {s['last_user']}")
        if s["last_assistant"]:
            lines.append(f"  asst: {s['last_assistant']}")
        if s["files"]:
            lines.append(f"  files: {', '.join(s['files'])}")
    print(wrap_rem_view("now", "\n".join(lines)))
    return 0


def cmd_recall(args: argparse.Namespace) -> int:
    base = Path(args.home).expanduser()
    conn = open_readonly(_db_path(base))
    try:
        hits = query_recall(
            conn,
            args.query,
            project=args.project,
            harness=args.harness,
            role=args.role,
            side=args.side,
            limit=args.limit,
        )
    finally:
        conn.close()
    if args.json:
        print(json.dumps({"_rem_view": True, "query": args.query, "hits": hits}, ensure_ascii=False, indent=2))
        return 0
    if not hits:
        print(wrap_rem_view("recall", f'(no matches for "{args.query}")'))
        return 0
    lines = [
        f"- {h['day']} [{h['harness']}/{h['project']}] {h['ref']}{_side_label(h)} ({h['role']}): {h['snippet']}"
        for h in hits
    ]
    print(wrap_rem_view("recall", "\n".join(lines)))
    return 0


def cmd_why(args: argparse.Namespace) -> int:
    base = Path(args.home).expanduser()
    conn = open_readonly(_db_path(base))
    try:
        res = query_why(conn, args.path, cwd=args.cwd or os.getcwd(), limit=args.limit)
    finally:
        conn.close()
    if args.json:
        res["_rem_view"] = True
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    lines: list[str] = [f"path: {res['query']}"]
    if res["git_log"]:
        lines.append("git log:")
        for g in res["git_log"]:
            lines.append(f"  {g}")
    if not res["hits"]:
        lines.append("(no recorded file edit sessions)")
    for h in res["hits"]:
        lines.append(f"- {h['day']} [{h['harness']}] {h['action']} {h['ref']}: {h['user_context']}")
    print(wrap_rem_view("why", "\n".join(lines)))
    return 0


def cmd_status(args: argparse.Namespace) -> int:
    base = Path(args.home).expanduser()
    conn = open_readonly(_db_path(base))
    try:
        rows = query_status(conn)
    finally:
        conn.close()
    if args.json:
        print(json.dumps({"_rem_view": True, "projects": rows}, ensure_ascii=False, indent=2))
        return 0
    if not rows:
        print(wrap_rem_view("status", "(no indexed projects)"))
        return 0
    lines = [f"{'PROJECT':28s} {'STATE':8s} {'DAYS':>4s} {'14D':>3s} {'60D':>3s} {'EP':>4s} {'LAST':10s} HARNESSES"]
    lines.append("-" * 82)
    for r in rows:
        lines.append(
            f"{r['project'][:28]:28s} {r['state']:8s} {r['days_total']:4d} "
            f"{r['days_14']:3d} {r['days_60']:3d} {r['episodes']:4d} {r['last_day']:10s} {r['harnesses']}"
        )
    print(wrap_rem_view("status", "\n".join(lines)))
    return 0


def cmd_show(args: argparse.Namespace) -> int:
    base = Path(args.home).expanduser()
    start_t, end_t = 0, None
    if args.turns:
        if "-" in args.turns:
            a, b = args.turns.split("-", 1)
            start_t = int(a) if a else 0
            end_t = int(b) if b else None
        else:
            start_t = int(args.turns)
            end_t = start_t
    conn = open_readonly(_db_path(base))
    try:
        res = query_show(conn, args.episode_id, start_turn=start_t, end_turn=end_t)
    finally:
        conn.close()
    if not res:
        print(f"Episode not found: {args.episode_id}", file=sys.stderr)
        return 1
    if args.json:
        res["_rem_view"] = True
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    lines = [
        f"episode: {res['episode_id']} ({res['day']} | {res['harness']} | {res['project'] or '-'}){_side_label(res)}",
        f"title:   {res['title']}",
        *(f"side:    {child}" for child in res["side_chat_ids"]),
        "",
    ]
    for t in res["turns"]:
        lines.append(f"[{t['turn_index']}] {t['role']} ({t['timestamp'] or '-'}):")
        lines.append(t["text"])
        lines.append("")
    print(wrap_rem_view("show", "\n".join(lines)))
    return 0


def cmd_candidates(args: argparse.Namespace) -> int:
    base = Path(args.home).expanduser()
    conn = open_readonly(_db_path(base))
    try:
        cands = select_candidates(conn, days=args.days, project=args.project, limit=args.limit)
    finally:
        conn.close()
    total_tok = sum(c.est_tokens for c in cands)
    if args.json:
        print(
            json.dumps(
                {
                    "count": len(cands),
                    "est_input_tokens": total_tok,
                    "candidates": [dataclasses.asdict(c) for c in cands],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0
    lines = [f"candidates={len(cands)} | est_input_tokens={total_tok:,}"]
    for c in cands[:30]:
        lines.append(f"- {c.local_day} [{c.harness}/{c.project_id or '-'}] {c.reason:24s} ~{c.est_tokens:4d}tok {c.episode_id}")
    print("\n".join(lines))
    return 0


def cmd_compile(args: argparse.Namespace) -> int:
    base = Path(args.home).expanduser()
    conn = open_readonly(_db_path(base))
    try:
        stats = compile_memory(
            conn,
            views_dir=_views_dir(base),
            recipe=args.recipe,
            model=args.model,
            llm_url=args.llm_url,
            days=args.days,
            project=args.project,
            limit=args.limit,
            from_scratch=args.from_scratch,
        )
    finally:
        conn.close()
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


def cmd_brief(args: argparse.Namespace) -> int:
    base = Path(args.home).expanduser()
    conn = open_readonly(_db_path(base))
    try:
        text = build_brief(
            conn,
            views_dir=_views_dir(base),
            cwd=args.cwd,
            recipe=args.recipe,
            hours=args.hours,
            primary_owner=_resolve_owner(),
        )
    finally:
        conn.close()
    print(text)
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    base = Path(args.home).expanduser()
    res = compare_recipes(_views_dir(base), args.recipe_a, args.recipe_b)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0


def cmd_doctor(args: argparse.Namespace) -> int:
    base = Path(args.home).expanduser()
    files, total_bytes = compute_dir_stats(_sot_dir(base))
    claude_cfg = Path.home() / ".claude/settings.json"
    cleanup_days = None
    if claude_cfg.is_file():
        try:
            cleanup_days = json.loads(claude_cfg.read_text(encoding="utf-8")).get("cleanupPeriodDays")
        except (json.JSONDecodeError, OSError):
            pass
    report = {
        "version": __version__,
        "host": default_host(),
        "rem_home": str(base),
        "remote": os.environ.get("REM_REMOTE") or _load_config().get("remote"),
        "rclone_installed": bool(shutil.which("rclone")),
        "zstd_cli_installed": bool(shutil.which("zstd")),
        "sot_files": files,
        "sot_mb": round(total_bytes / (1024 * 1024), 2),
        "r2_10gb_usage_pct": round((total_bytes / 10_000_000_000.0) * 100, 2),
        "index_exists": _db_path(base).is_file(),
        "claude_cleanupPeriodDays": cleanup_days,
        "warnings": [],
    }
    if cleanup_days is None or (isinstance(cleanup_days, int) and cleanup_days < 365):
        report["warnings"].append(
            "Claude Code cleanupPeriodDays is unset or < 365 (default 30d deletes local logs before capture if idle)."
        )
    if not report["rclone_installed"]:
        report["warnings"].append("rclone is not installed (`brew install rclone` for R2 / rclone crypt sync).")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="rem", description="rem: R2 raw log store + rebuildable local memory")
    p.add_argument("--home", default=str(_default_base_dir()), help="Local rem root (default: ~/.local/share/rem)")
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("capture", help="Capture new human-only harness logs into local SoT packs")
    sp.add_argument("--host", default=None)
    sp.add_argument("--tool-cap", type=int, default=DEFAULT_TOOL_CAP_BYTES)
    sp.add_argument("--no-repos", action="store_true")
    sp.add_argument("--dry-run", action="store_true")
    sp.set_defaults(func=cmd_capture)

    sp = sub.add_parser("push", help="Append-only push this host's SoT packs to R2 via rclone")
    sp.add_argument("--remote", default=None)
    sp.add_argument("--host", default=None)
    sp.add_argument("--force", action="store_true")
    sp.set_defaults(func=cmd_push)

    sp = sub.add_parser("pull", help="Pull all hosts' SoT packs from R2 via rclone")
    sp.add_argument("--remote", default=None)
    sp.set_defaults(func=cmd_pull)

    sp = sub.add_parser("rebuild", help="Rebuild local SQLite+FTS5 index from scratch from SoT")
    sp.add_argument("--from-scratch", action="store_true", help="(always builds fresh via atomic swap)")
    sp.set_defaults(func=cmd_rebuild)

    sp = sub.add_parser("sync", help="Run capture -> push -> pull -> rebuild")
    sp.add_argument("--remote", default=None)
    sp.add_argument("--host", default=None)
    sp.add_argument("--tool-cap", type=int, default=DEFAULT_TOOL_CAP_BYTES)
    sp.add_argument("--local-only", action="store_true")
    sp.add_argument("--force", action="store_true")
    sp.set_defaults(func=cmd_sync)

    sp = sub.add_parser("now", help="Cross-harness recent handoff (Claude/Codex/Agy/Grok)")
    sp.add_argument("--cwd", default=None)
    sp.add_argument("--hours", type=int, default=48)
    sp.add_argument("--limit", type=int, default=8)
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_now)

    sp = sub.add_parser("recall", help="Search human+assistant turns across all harnesses")
    sp.add_argument("query")
    sp.add_argument("--project", default=None)
    sp.add_argument("--harness", default=None)
    sp.add_argument("--role", choices=("user", "assistant"), default=None)
    sp.add_argument("--side", action="store_true", help="Search only side chats")
    sp.add_argument("--limit", type=int, default=10)
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_recall)

    sp = sub.add_parser("why", help="Trace why a file was created or edited from past conversations")
    sp.add_argument("path")
    sp.add_argument("--cwd", default=None)
    sp.add_argument("--limit", type=int, default=10)
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_why)

    sp = sub.add_parser("status", help="Show deterministic human activity across projects")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_status)

    sp = sub.add_parser("show", help="Show verbatim turns of an episode")
    sp.add_argument("episode_id")
    sp.add_argument("--turns", default=None, help="Turn range like 0-10 or 5")
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_show)

    sp = sub.add_parser("candidates", help="Stage 1 ($0 LLM): list high-signal sessions for card compilation")
    sp.add_argument("--days", type=int, default=30)
    sp.add_argument("--project", default=None)
    sp.add_argument("--limit", type=int, default=None)
    sp.add_argument("--json", action="store_true")
    sp.set_defaults(func=cmd_candidates)

    sp = sub.add_parser("compile", help="Stage 2: compile rebuildable session cards & project views")
    sp.add_argument("--recipe", default=DEFAULT_RECIPE)
    sp.add_argument("--model", default=DEFAULT_MODEL)
    sp.add_argument("--llm-url", default=DEFAULT_LLM_URL)
    sp.add_argument("--days", type=int, default=30)
    sp.add_argument("--project", default=None)
    sp.add_argument("--limit", type=int, default=50)
    sp.add_argument("--from-scratch", action="store_true")
    sp.set_defaults(func=cmd_compile)

    sp = sub.add_parser("brief", help="Factual project brief (recent sessions + compiled project view)")
    sp.add_argument("--cwd", default=None)
    sp.add_argument("--recipe", default=DEFAULT_RECIPE)
    sp.add_argument("--hours", type=int, default=72)
    sp.set_defaults(func=cmd_brief)

    sp = sub.add_parser("compare", help="Compare two compiled memory recipes side by side")
    sp.add_argument("recipe_a")
    sp.add_argument("recipe_b")
    sp.set_defaults(func=cmd_compare)

    sp = sub.add_parser("doctor", help="Check SoT size, rclone, zstd, and retention settings")
    sp.set_defaults(func=cmd_doctor)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))
