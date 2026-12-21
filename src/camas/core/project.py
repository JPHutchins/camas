# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

from .checkout import counterpart, worktree_names

if TYPE_CHECKING:
	from .hook_event import HookEvent


def project_base(root: str | None = None) -> Path:
	return Path(
		root or os.environ.get("CAMAS_PROJECT_DIR") or os.environ.get("CLAUDE_PROJECT_DIR") or "."
	).resolve()


def event_base(base: Path, event: HookEvent) -> Path:
	"""The project directory in the checkout `event` came from."""
	return (counterpart(base, Path(event.cwd)) if event.cwd else None) or base


def occupied(base: Path, event: HookEvent) -> bool:
	"""Whether a running subagent shares `base`'s checkout, which may then be mid-edit."""
	return bool(event.running_subagents) and not worktree_names(base).issuperset(
		f"agent-{agent_id}" for agent_id in event.running_subagents
	)
