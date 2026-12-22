# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

"""Real git repositories for the checkout tests."""

from __future__ import annotations

import shutil
import subprocess
from typing import TYPE_CHECKING

import pytest

from camas.core.checkout import git_env

if TYPE_CHECKING:
	from pathlib import Path


def git(directory: Path, *args: str) -> None:
	subprocess.run(
		[
			"git",
			"-c",
			"user.name=t",
			"-c",
			"user.email=t@t",
			"-c",
			"commit.gpgsign=false",
			*args,
		],
		cwd=directory,
		check=True,
		capture_output=True,
		env=git_env(),
	)


def create_repository(directory: Path) -> Path:
	"""A committed repository whose project lives in ``project/``."""
	(directory / "project").mkdir(parents=True)
	(directory / "project" / "tasks.py").write_text("", encoding="utf-8")
	git(directory, "init", "-b", "main")
	git(directory, "add", ".")
	git(directory, "commit", "-m", "init")
	return directory.resolve()


def add_worktree(repository: Path, directory: Path) -> Path:
	git(repository, "worktree", "add", "--detach", str(directory))
	return directory.resolve()


def track_files(directory: Path, *files: str) -> None:
	if shutil.which("git") is None:  # pragma: no cover — only hermetic builds lack git
		pytest.skip("needs a real git repository")
	git(directory, "init", "-b", "main")
	git(directory, "add", *files)


def write_files(directory: Path, *files: str) -> None:
	for file in files:
		(directory / file).parent.mkdir(parents=True, exist_ok=True)
		(directory / file).write_text("", encoding="utf-8")
