# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Final, NamedTuple

from .platform import env_case_insensitive


class Checkout(NamedTuple):
	toplevel: Path
	common_dir: Path
	linked: bool


def counterpart(base: Path, root: Path) -> Path | None:
	"""The directory in `root`'s checkout matching `base`, when both check out one repository."""
	ours: Final = checkout_of(base)
	theirs: Final = checkout_of(root)
	if ours is None or theirs is None or ours.common_dir != theirs.common_dir:
		return None
	return theirs.toplevel / base.resolve().relative_to(ours.toplevel)


def main_worktree(base: Path) -> Path | None:
	"""The directory in the repository's main worktree matching `base`, itself in a linked one."""
	checkout: Final = checkout_of(base)
	if checkout is None or not checkout.linked:
		return None
	main: Final = next(iter(worktrees(checkout.toplevel)), None)
	return (
		None
		if main is None or main.bare
		else main.toplevel / base.resolve().relative_to(checkout.toplevel)
	)


def worktree_names(base: Path) -> frozenset[str]:
	checkout: Final = checkout_of(base)
	return (
		frozenset()
		if checkout is None
		else frozenset(worktree.toplevel.name for worktree in worktrees(checkout.toplevel))
	)


def has_own_work(base: Path) -> bool:
	"""True when git cannot tell."""
	return git_output(
		base, "--no-optional-locks", "status", "--porcelain", "--untracked-files=normal"
	) != "" or has_own_commits(base, git_output(base, "symbolic-ref", "--short", "-q", "HEAD"))


def has_own_commits(base: Path, branch_line: str | None) -> bool:
	start: Final = starting_commit(base)
	return (
		start is None
		or git_output(
			base,
			"rev-list",
			"--count",
			"HEAD",
			"--not",
			start,
			*((f"--exclude=*/{branch_line.strip()}",) if branch_line is not None else ()),
			"--remotes",
		)
		!= "0\n"
	)


def starting_commit(base: Path) -> str | None:
	reflog: Final = git_output(base, "reflog", "show", "--format=%H", "HEAD")
	return reflog.split()[-1] if reflog else None


def checkout_of(path: Path) -> Checkout | None:
	"""The git checkout holding `path`, which need not exist."""
	resolved: Final = path.resolve()
	directory: Final = next((p for p in (resolved, *resolved.parents) if p.is_dir()), resolved)
	printed: Final = (
		git_output(directory, "rev-parse", "--show-toplevel", "--git-common-dir", "--git-dir") or ""
	)
	match [(directory / line).resolve() for line in printed.removesuffix("\n").split("\n")]:
		case [toplevel, common_dir, git_dir] if resolved.is_relative_to(toplevel):
			return Checkout(toplevel, common_dir, linked=git_dir != common_dir)
		case _:
			return None


class Worktree(NamedTuple):
	toplevel: Path
	bare: bool


def worktrees(toplevel: Path) -> tuple[Worktree, ...]:
	return parse_worktrees(git_output(toplevel, "worktree", "list", "--porcelain") or "")


def parse_worktrees(porcelain: str) -> tuple[Worktree, ...]:
	r"""
	>>> [w.bare for w in parse_worktrees("worktree /a.git\nbare\n\nworktree /b\nHEAD 1f\ndetached\n\n")]
	[True, False]
	"""
	return tuple(
		Worktree(Path(lines[0].removeprefix("worktree ")).resolve(), "bare" in lines)
		for lines in (block.split("\n") for block in porcelain.split("\n\n") if block)
	)


def git_output(directory: Path, *args: str) -> str | None:
	try:
		run: Final = subprocess.run(
			["git", "-C", str(directory), *args],
			stdin=subprocess.DEVNULL,
			capture_output=True,
			text=True,
			encoding="utf-8",
			errors="surrogateescape",
			check=False,
			env=git_env(),
		)
	except OSError:
		return None
	return run.stdout if run.returncode == 0 else None


def git_env() -> dict[str, str]:
	"""The environment without the variables that point git at another repository."""
	return {key: value for key, value in os.environ.items() if not is_git_env_var(key)}


def is_git_env_var(key: str) -> bool:
	return key.upper().startswith("GIT_") if env_case_insensitive() else key.startswith("GIT_")
