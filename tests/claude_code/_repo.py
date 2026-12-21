# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import subprocess
from typing import TYPE_CHECKING

if TYPE_CHECKING:
	from pathlib import Path


def write_worktree_agent(project: Path, name: str, *, tools: str) -> None:
	agents = project / ".claude" / "agents"
	agents.mkdir(parents=True, exist_ok=True)
	(agents / f"{name}.md").write_text(
		f"---\nname: {name}\ndescription: Does the one small task it is given.\n"
		f"model: haiku\nisolation: worktree\nmaxTurns: 8\ntools: {tools}\n---\n"
		"Do exactly the task you are given, in your current directory, and nothing else.\n"
	)


def commit_all(project: Path) -> None:
	"""A subagent's worktree holds only what is committed."""
	(project / ".gitignore").write_text(".claude/worktrees/\n.camas/\n__pycache__/\n*.log\n")
	for args in (
		("init", "-q", "-b", "main"),
		("add", "-A"),
		("-c", "commit.gpgsign=false", "commit", "-qm", "seed"),
	):
		subprocess.run(
			["git", "-c", "user.name=test", "-c", "user.email=test@example.invalid", *args],
			cwd=project,
			check=True,
		)


def worktrees_dir(project: Path) -> Path:
	return (project / ".claude" / "worktrees").resolve()
