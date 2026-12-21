# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

from typing import TYPE_CHECKING

from camas.core.hook_event import NO_EVENT
from camas.core.project import event_base, occupied, project_base

from ..repositories import add_worktree, create_repository

if TYPE_CHECKING:
	from pathlib import Path

	import pytest


def test_project_base_takes_the_first_root_that_is_set(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	base = tmp_path.resolve()
	monkeypatch.chdir(tmp_path)
	monkeypatch.setenv("CAMAS_PROJECT_DIR", str(tmp_path / "camas"))
	monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(tmp_path / "claude"))
	assert project_base(str(tmp_path / "flag")) == base / "flag"
	assert project_base("relative") == base / "relative"
	assert project_base("") == base / "camas"
	monkeypatch.setenv("CAMAS_PROJECT_DIR", "")
	assert project_base() == base / "claude"
	monkeypatch.setenv("CLAUDE_PROJECT_DIR", "")
	assert project_base() == base
	monkeypatch.delenv("CAMAS_PROJECT_DIR")
	monkeypatch.delenv("CLAUDE_PROJECT_DIR")
	assert project_base() == base


def test_event_base_follows_the_event_into_its_worktree(repository: Path, tmp_path: Path) -> None:
	linked = add_worktree(repository, tmp_path / "linked")
	event = NO_EVENT._replace(cwd=str(linked / "project"))
	assert event_base(repository / "project", event) == linked / "project"


def test_event_base_stays_without_a_checkout_of_the_same_repository(
	repository: Path, tmp_path: Path
) -> None:
	unrelated = create_repository(tmp_path / "unrelated")
	base = repository / "project"
	for cwd in (None, "", str(tmp_path), str(unrelated)):
		assert event_base(base, NO_EVENT._replace(cwd=cwd)) == base


def test_a_checkout_is_occupied_by_a_running_subagent_without_its_own_worktree(
	repository: Path, tmp_path: Path
) -> None:
	add_worktree(repository, tmp_path / "agent-isolated")
	base = repository / "project"
	assert not occupied(base, NO_EVENT._replace(running_subagents=("isolated",)))
	assert occupied(base, NO_EVENT._replace(running_subagents=("isolated", "shared")))


def test_outside_git_every_running_subagent_occupies_the_checkout(tmp_path: Path) -> None:
	assert occupied(tmp_path, NO_EVENT._replace(running_subagents=("a1",)))


def test_occupied_starts_no_git_without_running_subagents(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	def no_git(*args: object, **kwargs: object) -> None:
		raise AssertionError("git was started")

	monkeypatch.setattr("camas.core.checkout.subprocess.run", no_git)
	assert not occupied(tmp_path, NO_EVENT)
