# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import pytest

from camas.core.hook_event import NO_EVENT
from camas.core.project import event_base, occupied, project_base, search_path

from ..repositories import add_worktree, create_repository, git

if TYPE_CHECKING:
	from pathlib import Path


def test_project_base_takes_the_first_root_that_is_set(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	base = tmp_path.resolve()
	monkeypatch.chdir(tmp_path)
	monkeypatch.setenv("CAMAS_PROJECT_DIR", str(tmp_path / "camas"))
	monkeypatch.setenv("CLAUDE_PROJECT_DIR", str(tmp_path / "claude"))
	(tmp_path / "flag").mkdir()
	(tmp_path / "relative").mkdir()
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


@pytest.mark.parametrize("name", ["missing", "file"])
def test_project_base_refuses_a_root_that_is_not_a_directory(tmp_path: Path, name: str) -> None:
	(tmp_path / "file").touch()
	root = str(tmp_path / name)
	with pytest.raises(ValueError, match=re.escape(f"--root {root}: not a directory")):
		project_base(root)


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


def test_event_base_starts_no_git_for_an_event_from_the_base(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	monkeypatch.setattr("camas.core.checkout.subprocess.run", no_git)
	base = tmp_path.resolve()
	assert event_base(base, NO_EVENT._replace(cwd=str(tmp_path))) == base


def test_the_search_goes_on_above_a_linked_worktree_beside_its_main_checkout(
	repository: Path,
) -> None:
	linked = add_worktree(repository, repository.parent / "main-feature")
	assert search_path(linked / "project") == (linked / "project", linked, *linked.parents)


def test_the_search_ends_at_a_worktree_nested_in_another_linked_one(repository: Path) -> None:
	outer = add_worktree(repository, repository.parent / "main-feature")
	inner = add_worktree(repository, outer / ".claude" / "worktrees" / "agent-1")
	assert search_path(inner / "project") == (inner / "project", inner)
	assert search_path(outer / ".claude") == (outer / ".claude", outer, *outer.parents)


def test_the_search_goes_on_above_a_worktree_nested_in_another_repository(
	repository: Path, tmp_path: Path
) -> None:
	linked = add_worktree(create_repository(tmp_path / "library"), repository / "library")
	assert search_path(linked) == (linked, *linked.parents)


@pytest.mark.parametrize("git_dir", [".git", ".bare"])
def test_a_directory_around_a_bare_repository_and_its_worktrees_is_no_checkout(
	repository: Path, tmp_path: Path, git_dir: str
) -> None:
	around = tmp_path / "around"
	git(repository, "clone", "--bare", str(repository), str(around / git_dir))
	if git_dir != ".git":
		(around / ".git").write_text(f"gitdir: ./{git_dir}\n", encoding="utf-8")
	linked = add_worktree(around / git_dir, around / "feature")
	assert search_path(linked) == (linked, *linked.parents)


def test_the_search_ends_at_the_top_of_a_linked_worktree(repository: Path) -> None:
	linked = add_worktree(repository, repository / ".claude" / "worktrees" / "agent-1")
	assert search_path(linked / "project") == (linked / "project", linked)
	assert search_path(linked) == (linked,)
	assert search_path(repository / "project") == (
		repository / "project",
		repository,
		*repository.parents,
	)


@pytest.mark.parametrize("name", ["vendored", "worktrees/vendored"])
def test_the_search_goes_on_above_a_submodule(repository: Path, tmp_path: Path, name: str) -> None:
	library = create_repository(tmp_path / "library")
	git(
		repository,
		"-c",
		"protocol.file.allow=always",
		"submodule",
		"add",
		str(library),
		name,
	)
	submodule = repository / name
	assert (submodule / ".git").is_file()
	assert search_path(submodule) == (submodule, *submodule.parents)


def test_the_search_goes_on_above_a_git_file_that_names_no_directory(tmp_path: Path) -> None:
	(tmp_path / ".git").write_text("commondir")
	assert search_path(tmp_path) == (tmp_path, *tmp_path.parents)


def no_git(*args: object, **kwargs: object) -> None:
	raise AssertionError("git was started")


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
	monkeypatch.setattr("camas.core.checkout.subprocess.run", no_git)
	assert not occupied(tmp_path, NO_EVENT)
