"""Project path normalization across repositories and git worktrees."""

from __future__ import annotations

import dataclasses
import os
import re
import urllib.parse
from pathlib import Path
from typing import Iterable

DEFAULT_OWNER = os.environ.get("REM_OWNER", "")

_GITHUB_SRC_RE = re.compile(
    r"(?:^|[\s\"'=:(])(?:file://)?(?:/Users/[^/\s\"')]+|/home/[^/\s\"')]+|~)/(?:src|dev)/github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)(?=/|$|[\s\"'):,])"
)
_CODEX_WT_RE = re.compile(
    r"(?:^|[\s\"'=:(])(?:file://)?(?:/Users/[^/\s\"')]+|/home/[^/\s\"')]+|~)/\.codex/worktrees/[A-Za-z0-9_-]+/([A-Za-z0-9_.-]+)(?=/|$|[\s\"'):,])"
)
_CLAUDE_TMP_WT_RE = re.compile(
    r"(?:/private)?/tmp/claude-[0-9]+/-(?:Users|home)-[A-Za-z0-9_.-]+-(?:src|dev)-github-com-([A-Za-z0-9_.-]+?)-([A-Za-z0-9_.-]+?)--claude-worktrees-[A-Za-z0-9_.-]+"
)
_IGNORED_NAMES = frozenset({".git", ".claude", ".codex", ".agents", "node_modules", "__pycache__"})


@dataclasses.dataclass(frozen=True)
class ProjectRef:
    project_id: str
    owner: str
    name: str
    kind: str


def _make_ref(owner: str, repo: str, primary_owner: str = DEFAULT_OWNER) -> ProjectRef | None:
    owner = owner.strip()
    repo = repo.strip().rstrip("/")
    if repo.endswith(".git"):
        repo = repo[:-4]
    if repo.endswith("-worktrees") and len(repo) > len("-worktrees"):
        repo = repo[: -len("-worktrees")]
    if not owner or not repo or repo in _IGNORED_NAMES or repo.startswith("."):
        return None
    if primary_owner and owner.lower() == primary_owner.lower():
        return ProjectRef(project_id=repo, owner=primary_owner, name=repo, kind="owned")
    if not owner or owner == "_local":
        return ProjectRef(project_id=repo, owner="", name=repo, kind="owned")
    return ProjectRef(project_id=f"{owner}/{repo}", owner=owner, name=repo, kind="external")


def resolve_project_from_path(raw_path: str | None, primary_owner: str = DEFAULT_OWNER) -> ProjectRef | None:
    """Resolve a filesystem path or file URI to a canonical ProjectRef."""
    if not raw_path:
        return None
    text = urllib.parse.unquote(raw_path.strip())
    if text.startswith("file://"):
        text = text[len("file://") :]

    m = _GITHUB_SRC_RE.search(text)
    if m:
        return _make_ref(m.group(1), m.group(2), primary_owner)

    m = _CODEX_WT_RE.search(text)
    if m:
        return _make_ref(primary_owner or "_local", m.group(1), primary_owner)

    m = _CLAUDE_TMP_WT_RE.search(text)
    if m:
        return _make_ref(m.group(1), m.group(2), primary_owner)

    return None


def extract_projects_from_text(text: str, primary_owner: str = DEFAULT_OWNER) -> list[ProjectRef]:
    """Extract canonical project references appearing in paths inside arbitrary text."""
    if not text:
        return []
    decoded = urllib.parse.unquote(text)
    found: dict[str, ProjectRef] = {}
    for m in _GITHUB_SRC_RE.finditer(decoded):
        ref = _make_ref(m.group(1), m.group(2), primary_owner)
        if ref and ref.project_id not in found:
            found[ref.project_id] = ref
    for m in _CODEX_WT_RE.finditer(decoded):
        ref = _make_ref(primary_owner or "_local", m.group(1), primary_owner)
        if ref and ref.project_id not in found:
            found[ref.project_id] = ref
    for m in _CLAUDE_TMP_WT_RE.finditer(decoded):
        ref = _make_ref(m.group(1), m.group(2), primary_owner)
        if ref and ref.project_id not in found:
            found[ref.project_id] = ref
    return list(found.values())


WRITE_TOOL_NAMES = frozenset(
    {
        "Write",
        "Edit",
        "MultiEdit",
        "NotebookEdit",
        "apply_patch",
        "fileChange",
        "write_file",
        "edit_file",
        "create_file",
        "replace_in_file",
        "str_replace_editor",
    }
)


def extract_write_projects_from_tool(
    tool_name: str, serialized_args: str, primary_owner: str = DEFAULT_OWNER
) -> list[ProjectRef]:
    """Return projects mutated by a file-writing tool call."""
    if tool_name in WRITE_TOOL_NAMES:
        return extract_projects_from_text(serialized_args, primary_owner)
    if tool_name in {"Bash", "exec_command", "shell", "shell_command", "run_command", "bash"}:
        if "git " in serialized_args and (" commit" in serialized_args or " init" in serialized_args):
            return extract_projects_from_text(serialized_args, primary_owner)
    return []


def collect_local_repo_inventory(
    home_dir: Path | None = None, primary_owner: str = DEFAULT_OWNER
) -> list[str]:
    """Scan local ~/src/github.com and ~/dev/github.com for present repositories."""
    root = (home_dir or Path.home()).expanduser()
    present: set[str] = set()
    for sub in ("src/github.com", "dev/github.com"):
        gh = root / sub
        if not gh.is_dir():
            continue
        for owner_dir in gh.iterdir():
            if not owner_dir.is_dir() or owner_dir.name.startswith("."):
                continue
            owner = owner_dir.name
            for repo_dir in owner_dir.iterdir():
                if not repo_dir.is_dir() or repo_dir.name.startswith("."):
                    continue
                ref = _make_ref(owner, repo_dir.name, primary_owner)
                if ref:
                    present.add(ref.project_id)
    return sorted(present)


def merge_unique_refs(refs: Iterable[ProjectRef]) -> list[ProjectRef]:
    out: dict[str, ProjectRef] = {}
    for r in refs:
        if r.project_id not in out:
            out[r.project_id] = r
    return list(out.values())
