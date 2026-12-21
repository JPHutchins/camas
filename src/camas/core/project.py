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
	"""`start` and the directories above it, as far as the top of a linked worktree: the checkout
	around a nested worktree is another one.
	"""
	directories: Final = (start, *start.parents)
	return directories[
		: next(
			(count for count, d in enumerate(directories, 1) if is_linked_worktree(d)),
			len(directories),
		)
	]


def is_linked_worktree(directory: Path) -> bool:
	"""Git keeps a `commondir` file for a linked worktree, but not for a submodule."""
	try:
		link: Final = (directory / ".git").read_text(encoding="utf-8", errors="surrogateescape")
	except OSError:
		return False
	return (
		link.startswith("gitdir:")
		and (directory / link.removeprefix("gitdir:").strip() / "commondir").is_file()
	)
