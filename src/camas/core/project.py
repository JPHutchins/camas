# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Final

from .checkout import counterpart, worktree_names

if TYPE_CHECKING:
	from .hook_event import HookEvent


def project_base(root: str | None = None) -> Path:
	"""
	Raises:
		ValueError: when `root` is given and is not a directory.
	"""
	if root and not Path(root).is_dir():
		raise ValueError(f"--root {root}: not a directory")
	return Path(
		root or os.environ.get("CAMAS_PROJECT_DIR") or os.environ.get("CLAUDE_PROJECT_DIR") or "."
	).resolve()


def event_base(base: Path, event: HookEvent) -> Path:
	"""The project directory in the checkout `event` came from."""
	if not event.cwd or Path(event.cwd).resolve() == base:
		return base
	return counterpart(base, Path(event.cwd)) or base


def occupied(base: Path, event: HookEvent) -> bool:
	"""Whether a running subagent shares `base`'s checkout, which may then be mid-edit."""
	return bool(event.running_subagents) and not worktree_names(base).issuperset(
		f"agent-{agent_id}" for agent_id in event.running_subagents
	)


def search_path(start: Path) -> tuple[Path, ...]:
	"""`start` and the directories above it, as far as the top of a worktree nested in another
	checkout of its repository.
	"""
	directories: Final = (start, *start.parents)
	return directories[
		: next(
			(
				count
				for count, directory in enumerate(directories, 1)
				if is_nested_worktree(directory)
			),
			len(directories),
		)
	]


def is_nested_worktree(directory: Path) -> bool:
	git_dir: Final = git_dir_of(directory)
	return is_linked(git_dir) and any(
		common_dir_of(outer) == common_dir_of(git_dir)
		for outer in map(git_dir_of, directory.parents)
		if has_files_checked_out(outer)
	)


def git_dir_of(directory: Path) -> Path:
	"""Where git keeps the checkout whose top is `directory`; nothing is there for any other one."""
	dot_git: Final = directory / ".git"
	link: Final = read_text(dot_git)
	return (
		directory / link.removeprefix("gitdir:").strip() if link.startswith("gitdir:") else dot_git
	)


def is_linked(git_dir: Path) -> bool:
	"""Git keeps a `commondir` file for a linked worktree, but not for a submodule."""
	return exists(git_dir / "commondir")


def has_files_checked_out(git_dir: Path) -> bool:
	"""Git keeps an `index` for each checkout, but not for a bare repository."""
	return exists(git_dir / "index")


def common_dir_of(git_dir: Path) -> Path:
	return (git_dir / read_text(git_dir / "commondir").strip()).resolve()


def read_text(path: Path) -> str:
	try:
		return path.read_text(encoding="utf-8", errors="surrogateescape")
	except (OSError, ValueError):
		return ""


def exists(path: Path) -> bool:
	try:
		path.stat()
	except (OSError, ValueError):
		return False
	return True
