"""Layer 2 Stage 1 (candidate filter) and Stage 2 (rebuildable LLM session cards & summaries)."""

from __future__ import annotations

import dataclasses
import datetime
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import urllib.request
from pathlib import Path
from typing import Any, Callable

from rem.projects import DEFAULT_OWNER, resolve_project_from_path
from rem.queries import query_now, wrap_rem_view

DEFAULT_LLM_URL = os.environ.get("REM_LLM_URL", "http://127.0.0.1:8080/v1")
DEFAULT_MODEL = os.environ.get("REM_MODEL", "local-model")
DEFAULT_RECIPE = "default"
MAX_CARD_TRANSCRIPT_CHARS = 12000
MAX_CARD_EST_TOKENS = MAX_CARD_TRANSCRIPT_CHARS // 4

LLMCaller = Callable[[str, str, str], str]

_FRICTION_PATTERNS = (
    re.compile(r"(?:違う|ちがう|いや[、,\s]|そうじゃな|じゃなくて|やめて|いらない|不要|戻して|やり直|わかってない|ズレてる|ずれてる|過剰|やりすぎ)"),
    re.compile(r"(?i)\b(?:no[,\s]+|not what i|wrong|don'?t do|revert|undo|stop doing|instead of|too complex|over-?engineered)\b"),
)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)```", re.IGNORECASE)
_THINK_RE = re.compile(r"<think>[\s\S]*?</think>", re.IGNORECASE)


@dataclasses.dataclass(frozen=True)
class CandidateSession:
    episode_id: str
    local_day: str
    harness: str
    project_id: str | None
    title: str
    human_turns: int
    friction_turns: tuple[int, ...]
    file_edits: int
    est_tokens: int
    content_hash: str
    reason: str


def _normalize_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip())


def select_candidates(
    conn: sqlite3.Connection,
    *,
    days: int | None = None,
    project: str | None = None,
    min_human_turns: int = 2,
    limit: int | None = None,
) -> list[CandidateSession]:
    """Stage 1 ($0 LLM): deterministically filter human sessions worth distilling into cards."""
    where: list[str] = []
    params: list[Any] = []
    if days is not None:
        cutoff = (datetime.date.today() - datetime.timedelta(days=days)).isoformat()
        where.append("local_day >= ?")
        params.append(cutoff)
    if project:
        where.append("project_id = ?")
        params.append(project)

    sql = "SELECT episode_id, local_day, harness, project_id, title FROM sessions "
    if where:
        sql += "WHERE " + " AND ".join(where) + " "
    sql += "ORDER BY ended_at DESC"
    sessions = conn.execute(sql, params).fetchall()

    candidates: list[CandidateSession] = []
    for s in sessions:
        eid = s["episode_id"]
        turns = conn.execute(
            "SELECT turn_index, role, text FROM turns WHERE episode_id = ? ORDER BY turn_index",
            (eid,),
        ).fetchall()
        user_turns = [t for t in turns if t["role"] == "user"]
        if not user_turns:
            continue

        friction_indices: list[int] = []
        prev_was_assistant = False
        for t in turns:
            if t["role"] == "assistant":
                prev_was_assistant = True
                continue
            txt = t["text"]
            if prev_was_assistant and any(p.search(txt) for p in _FRICTION_PATTERNS):
                friction_indices.append(int(t["turn_index"]))
            prev_was_assistant = False

        fe_cnt = conn.execute(
            "SELECT COUNT(*) AS c FROM file_events WHERE episode_id = ?",
            (eid,),
        ).fetchone()["c"]

        reasons: list[str] = []
        if friction_indices:
            reasons.append(f"friction({len(friction_indices)})")
        if fe_cnt > 0:
            reasons.append(f"edits({fe_cnt})")
        if len(user_turns) >= min_human_turns:
            reasons.append(f"turns({len(user_turns)})")

        if not reasons:
            continue

        h = hashlib.sha256()
        total_bytes = 0
        for t in turns:
            payload = f"{t['turn_index']}:{t['role']}:{t['text']}\n".encode("utf-8", errors="ignore")
            h.update(payload)
            total_bytes += len(payload)

        est_tokens = min(MAX_CARD_EST_TOKENS, max(200, total_bytes // 4))
        candidates.append(
            CandidateSession(
                episode_id=eid,
                local_day=s["local_day"],
                harness=s["harness"],
                project_id=s["project_id"],
                title=s["title"],
                human_turns=len(user_turns),
                friction_turns=tuple(friction_indices),
                file_edits=int(fe_cnt),
                est_tokens=est_tokens,
                content_hash=h.hexdigest()[:16],
                reason="+".join(reasons),
            )
        )
        if limit is not None and len(candidates) >= limit:
            break

    return candidates


def extract_json_object(raw: str) -> dict[str, Any] | None:
    if not raw:
        return None
    cleaned = _THINK_RE.sub("", raw).strip()
    m = _JSON_FENCE_RE.search(cleaned)
    if m:
        cleaned = m.group(1).strip()
    try:
        obj = json.loads(cleaned)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start >= 0 and end > start:
        try:
            obj = json.loads(cleaned[start : end + 1])
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def make_llm_caller(
    *,
    llm_url: str = DEFAULT_LLM_URL,
    compile_cwd: Path | None = None,
    timeout: int = 180,
) -> LLMCaller:
    """Create an LLM caller supporting local OpenAI-compatible HTTP or isolated cli:<agent>."""
    endpoint = llm_url.rstrip("/") + "/chat/completions"
    work_dir = compile_cwd or (Path.home() / ".local/share/rem/compile")
    work_dir.mkdir(parents=True, exist_ok=True)

    def _call(model: str, system_prompt: str, user_prompt: str) -> str:
        if model.startswith("cli:"):
            tool = model.split(":", 1)[1].strip()
            combined = f"{system_prompt}\n\n---\n\n{user_prompt}"
            if tool == "claude":
                cmd = ["claude", "-p", "--disable-slash-commands", "--disallowedTools", "Write,Edit,Bash,Agent"]
                res = subprocess.run(cmd, input=combined, cwd=str(work_dir), capture_output=True, text=True, timeout=timeout, check=True)
                return res.stdout
            if tool == "codex":
                cmd = ["codex", "exec", "-s", "read-only", "--ephemeral", "-C", str(work_dir), "-"]
                res = subprocess.run(cmd, input=combined, capture_output=True, text=True, timeout=timeout, check=True)
                return res.stdout
            if tool == "grok":
                cmd = ["grok", "-p", combined, "--cwd", str(work_dir), "--always-approve"]
                res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=True)
                return res.stdout
            raise ValueError(f"Unsupported CLI backend: {model}")

        body = json.dumps(
            {
                "model": model,
                "temperature": 0.1,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            endpoint,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        return str(payload["choices"][0]["message"]["content"])

    return _call


def verify_moment_citation(
    turns_by_index: dict[int, tuple[str, str]],
    turn_index: int,
    quote: str,
) -> bool:
    """Strictly verify that a moment cites a real role='user' turn verbatim."""
    entry = turns_by_index.get(turn_index)
    if not entry:
        return False
    role, text = entry
    if role != "user":
        return False
    q = _normalize_ws(quote)
    if len(q) < 4:
        return False
    return q in _normalize_ws(text)


def _format_session_for_card(
    conn: sqlite3.Connection,
    cand: CandidateSession,
    max_chars: int = MAX_CARD_TRANSCRIPT_CHARS,
) -> tuple[str, dict[int, tuple[str, str]]]:
    rows = conn.execute(
        "SELECT turn_index, role, text FROM turns WHERE episode_id = ? ORDER BY turn_index",
        (cand.episode_id,),
    ).fetchall()
    turns_map: dict[int, tuple[str, str]] = {}
    chunks: list[str] = [
        f"episode_id: {cand.episode_id}",
        f"day: {cand.local_day} | harness: {cand.harness} | project: {cand.project_id or '-'}",
        f"friction_hint_turns: {list(cand.friction_turns)}",
        "",
    ]
    used = sum(len(c) for c in chunks)
    for r in rows:
        idx = int(r["turn_index"])
        role = str(r["role"])
        txt = str(r["text"])
        turns_map[idx] = (role, txt)
        excerpt = txt if role == "user" else (txt[:1200] + ("..." if len(txt) > 1200 else ""))
        block = f"[{idx}] {role}: {excerpt}\n"
        if used + len(block) > max_chars and idx not in cand.friction_turns:
            continue
        chunks.append(block)
        used += len(block)
    return "\n".join(chunks), turns_map


_CARD_SYSTEM_PROMPT = """You extract structured factual session cards from a human-AI coding transcript.
Return ONLY valid JSON with keys:
- "goal": string (1 short sentence of what the human was trying to accomplish)
- "decisions": list of short strings (concrete choices made)
- "rejected": list of short strings (approaches explicitly rejected and WHY)
- "open_threads": list of short strings (unfinished items)
- "moments": list of objects {"turn_index": int, "kind": "friction"|"pivot"|"preference", "quote": string, "why": string}
- "agent_mistakes": list of objects {"turn_index": int, "quote": string, "pattern": string, "rule_hint": string}

Strict rules:
- Every "quote" MUST be copied VERBATIM (character-for-character substring) from a [turn_index] user: line.
- Never quote assistant lines.
- If a list has nothing concrete, return []. Never invent or pad.
- Write concise notes matching the language of the transcript."""


def _load_cards_cache(cards_dir: Path) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if not cards_dir.is_dir():
        return cache
    for p in sorted(cards_dir.glob("*.jsonl")):
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and obj.get("cache_key"):
                cache[str(obj["cache_key"])] = obj
    return cache


def _save_cards_by_month(cards_dir: Path, cards: list[dict[str, Any]]) -> None:
    cards_dir.mkdir(parents=True, exist_ok=True)
    by_ym: dict[str, list[dict[str, Any]]] = {}
    for c in cards:
        ym = str(c.get("local_day") or "0000-00")[:7]
        by_ym.setdefault(ym, []).append(c)
    for ym, items in sorted(by_ym.items()):
        items_sorted = sorted(items, key=lambda x: (str(x.get("local_day")), str(x.get("episode_id"))))
        out_path = cards_dir / f"{ym}.jsonl"
        tmp = out_path.with_suffix(".tmp")
        tmp.write_text(
            "\n".join(json.dumps(it, ensure_ascii=False, separators=(",", ":")) for it in items_sorted) + "\n",
            encoding="utf-8",
        )
        tmp.replace(out_path)


def compile_memory(
    conn: sqlite3.Connection,
    *,
    views_dir: Path,
    recipe: str = DEFAULT_RECIPE,
    model: str = DEFAULT_MODEL,
    llm_caller: LLMCaller | None = None,
    llm_url: str = DEFAULT_LLM_URL,
    days: int | None = 30,
    project: str | None = None,
    limit: int | None = 50,
    from_scratch: bool = False,
) -> dict[str, Any]:
    """Stage 2: build/update cached session cards and compile deterministic Markdown views from cards."""
    recipe_dir = views_dir / recipe
    cards_dir = recipe_dir / "cards"
    if from_scratch and recipe_dir.exists():
        import shutil

        shutil.rmtree(recipe_dir)

    candidates = select_candidates(conn, days=days, project=project, limit=limit)
    existing_cache = {} if from_scratch else _load_cards_cache(cards_dir)
    caller = llm_caller or make_llm_caller(llm_url=llm_url)

    all_cards_by_key: dict[str, dict[str, Any]] = dict(existing_cache)
    compiled_new = 0
    cache_hits = 0
    verified_moments = 0
    dropped_moments = 0

    for cand in candidates:
        cache_key = f"{recipe}:{model}:{cand.episode_id}:{cand.content_hash}"
        if cache_key in all_cards_by_key:
            cache_hits += 1
            continue

        transcript, turns_map = _format_session_for_card(conn, cand)
        raw_out = caller(model, _CARD_SYSTEM_PROMPT, transcript)
        parsed = extract_json_object(raw_out) or {}

        clean_moments: list[dict[str, Any]] = []
        for m in parsed.get("moments") or []:
            if not isinstance(m, dict):
                continue
            try:
                ti = int(m.get("turn_index"))
            except (TypeError, ValueError):
                dropped_moments += 1
                continue
            quote = str(m.get("quote") or "").strip()
            if verify_moment_citation(turns_map, ti, quote):
                clean_moments.append(
                    {
                        "ref": f"{cand.episode_id}#{ti}",
                        "turn_index": ti,
                        "kind": str(m.get("kind") or "friction"),
                        "quote": quote,
                        "why": str(m.get("why") or "").strip(),
                    }
                )
                verified_moments += 1
            else:
                dropped_moments += 1

        clean_mistakes: list[dict[str, Any]] = []
        for am in parsed.get("agent_mistakes") or []:
            if not isinstance(am, dict):
                continue
            try:
                ti = int(am.get("turn_index"))
            except (TypeError, ValueError):
                continue
            quote = str(am.get("quote") or "").strip()
            if verify_moment_citation(turns_map, ti, quote):
                clean_mistakes.append(
                    {
                        "ref": f"{cand.episode_id}#{ti}",
                        "quote": quote,
                        "pattern": str(am.get("pattern") or "").strip(),
                        "rule_hint": str(am.get("rule_hint") or "").strip(),
                    }
                )

        card = {
            "cache_key": cache_key,
            "recipe": recipe,
            "model": model,
            "episode_id": cand.episode_id,
            "local_day": cand.local_day,
            "harness": cand.harness,
            "project_id": cand.project_id,
            "content_hash": cand.content_hash,
            "goal": str(parsed.get("goal") or cand.title).strip(),
            "decisions": [str(x).strip() for x in (parsed.get("decisions") or []) if str(x).strip()],
            "rejected": [str(x).strip() for x in (parsed.get("rejected") or []) if str(x).strip()],
            "open_threads": [str(x).strip() for x in (parsed.get("open_threads") or []) if str(x).strip()],
            "moments": clean_moments,
            "agent_mistakes": clean_mistakes,
        }
        all_cards_by_key[cache_key] = card
        compiled_new += 1

    all_cards = list(all_cards_by_key.values())
    _save_cards_by_month(cards_dir, all_cards)
    render_stats = render_views_from_cards(recipe_dir, all_cards, recipe=recipe, model=model)

    return {
        "recipe": recipe,
        "model": model,
        "candidates": len(candidates),
        "compiled_new": compiled_new,
        "cache_hits": cache_hits,
        "total_cards": len(all_cards),
        "verified_moments_new": verified_moments,
        "dropped_unverified_moments": dropped_moments,
        **render_stats,
    }


def render_views_from_cards(
    recipe_dir: Path,
    cards: list[dict[str, Any]],
    *,
    recipe: str,
    model: str,
) -> dict[str, Any]:
    """Deterministically compile Markdown views from cards alone (zero telephone-game drift)."""
    proj_dir = recipe_dir / "projects"
    proj_dir.mkdir(parents=True, exist_ok=True)

    by_proj: dict[str, list[dict[str, Any]]] = {}
    all_mistakes: list[dict[str, Any]] = []
    for c in sorted(cards, key=lambda x: (str(x.get("local_day")), str(x.get("episode_id"))), reverse=True):
        pid = str(c.get("project_id") or "_general")
        by_proj.setdefault(pid, []).append(c)
        for m in c.get("agent_mistakes") or []:
            all_mistakes.append({**m, "day": c.get("local_day"), "project": pid})

    for pid, pcards in sorted(by_proj.items()):
        safe_name = pid.replace("/", "__")
        lines = [f"# {pid}", ""]
        decisions = [(c["local_day"], d) for c in pcards for d in (c.get("decisions") or [])][:12]
        rejected = [(c["local_day"], r) for c in pcards for r in (c.get("rejected") or [])][:12]
        opens = [(c["local_day"], o) for c in pcards for o in (c.get("open_threads") or [])][:8]
        moments = [(c["local_day"], m) for c in pcards for m in (c.get("moments") or [])][:10]

        if decisions:
            lines.append("## Decisions")
            for day, d in decisions:
                lines.append(f"- [{day}] {d}")
            lines.append("")
        if rejected:
            lines.append("## Rejected Approaches (Why Not)")
            for day, r in rejected:
                lines.append(f"- [{day}] {r}")
            lines.append("")
        if opens:
            lines.append("## Open Threads")
            for day, o in opens:
                lines.append(f"- [{day}] {o}")
            lines.append("")
        if moments:
            lines.append("## Verbatim Friction & Pivot Moments")
            for day, m in moments:
                lines.append(f"- [{day}] ({m['kind']}) `{m['ref']}`: \"{m['quote']}\" ({m.get('why', '')})")
            lines.append("")

        (proj_dir / f"{safe_name}.md").write_text("\n".join(lines), encoding="utf-8")

    rule_lines = ["# AGENTS.md / CLAUDE.md Rule Candidates (Review & Approve Manually)", ""]
    if not all_mistakes:
        rule_lines.append("(no verified agent mistake citations yet)")
    else:
        for m in all_mistakes[:30]:
            rule_lines.append(
                f"- [{m['day']} / {m['project']}] `{m['ref']}`: {m.get('rule_hint') or m.get('pattern')} (quote: \"{m['quote']}\")"
            )
    (recipe_dir / "rule_candidates.md").write_text("\n".join(rule_lines) + "\n", encoding="utf-8")

    idx_lines = [f"# rem memory index (recipe={recipe}, model={model})", ""]
    for pid, pcards in sorted(by_proj.items(), key=lambda kv: kv[1][0].get("local_day", ""), reverse=True)[:40]:
        latest = pcards[0].get("local_day", "-")
        m_cnt = sum(len(c.get("moments") or []) for c in pcards)
        r_cnt = sum(len(c.get("rejected") or []) for c in pcards)
        idx_lines.append(f"- `{pid}` (latest {latest}, {len(pcards)} cards, {r_cnt} rejected, {m_cnt} moments) -> `projects/{pid.replace('/', '__')}.md`")
    (recipe_dir / "INDEX.md").write_text("\n".join(idx_lines) + "\n", encoding="utf-8")

    meta = {
        "recipe": recipe,
        "model": model,
        "built_at": datetime.datetime.now(datetime.timezone.utc).isoformat().replace("+00:00", "Z"),
        "projects": len(by_proj),
        "cards": len(cards),
        "rule_candidates": len(all_mistakes),
    }
    (recipe_dir / "build_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"projects_rendered": len(by_proj), "rule_candidates": len(all_mistakes)}


def build_brief(
    conn: sqlite3.Connection,
    *,
    views_dir: Path,
    cwd: str | None = None,
    recipe: str = DEFAULT_RECIPE,
    hours: int = 72,
    primary_owner: str = DEFAULT_OWNER,
) -> str:
    """Build a crisp, factual, token-bounded project brief (wrapped in <rem-view>)."""
    now = query_now(conn, cwd=cwd, hours=hours, limit=5, primary_owner=primary_owner)
    proj = now["project"]
    lines = [f"project={proj or 'all'} | recipe={recipe} | indexed={now['indexed_through'] or '-'}"]
    if now["git_status"]:
        lines.append("git:")
        lines.extend(f"  {g}" for g in now["git_status"][:8])

    if now["sessions"]:
        lines.append("recent sessions:")
        for s in now["sessions"]:
            lines.append(f"- [{s['harness']}] {s['ended_at'][:16]} {s['episode_id']}: {s['last_user']}")
            if s["files"]:
                lines.append(f"  files: {', '.join(s['files'])}")

    if proj:
        pfile = views_dir / recipe / "projects" / f"{proj.replace('/', '__')}.md"
        if pfile.is_file():
            content = pfile.read_text(encoding="utf-8", errors="replace").strip()
            lines.append("")
            lines.append(content[:2500])

    return wrap_rem_view("brief", "\n".join(lines))


def compare_recipes(views_dir: Path, recipe_a: str, recipe_b: str) -> dict[str, Any]:
    """Compare two compiled memory recipes side by side."""
    out: dict[str, Any] = {}
    for name in (recipe_a, recipe_b):
        rdir = views_dir / name
        cards = list(_load_cards_cache(rdir / "cards").values())
        meta_path = rdir / "build_meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
        out[name] = {
            "exists": rdir.is_dir(),
            "cards": len(cards),
            "moments": sum(len(c.get("moments") or []) for c in cards),
            "rejected": sum(len(c.get("rejected") or []) for c in cards),
            "rule_candidates": sum(len(c.get("agent_mistakes") or []) for c in cards),
            "meta": meta,
        }
    return out
