# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import shutil
import subprocess
import sys
from typing import TYPE_CHECKING

import pytest

from camas.core.checkout import (
	Checkout,
	checkout_of,
	counterpart,
	git_output,
	has_own_work,
	main_worktree,
	worktree_names,
)

from ..repositories import add_worktree, create_repository, git

if TYPE_CHECKING:
	from pathlib import Path


@pytest.mark.parametrize(
	"inside", [".", "project", "project/tasks.py", "project/tasks.py/x", "not/there/yet.py"]
)
def test_checkout_of_any_path_inside(repository: Path, inside: str) -> None:
	assert checkout_of(repository / inside) == Checkout(
		repository, repository / ".git", linked=False
	)


def test_checkout_of_a_linked_worktree(repository: Path) -> None:
	linked = add_worktree(repository, repository / ".claude" / "worktrees" / "agent-1")
	assert checkout_of(linked / "project") == Checkout(linked, repository / ".git", linked=True)


def test_a_git_that_prints_an_unknown_option_back_still_finds_the_checkout(
	repository: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	linked = add_worktree(repository, repository / "worktrees" / "agent-1")

	def old_git(directory: Path, *args: str) -> str | None:
		unknown = [arg for arg in args if arg.startswith("--path-format")]
		printed = git_output(directory, *(arg for arg in args if arg not in unknown))
		return None if printed is None else "".join(f"{arg}\n" for arg in unknown) + printed

	monkeypatch.setattr("camas.core.checkout.git_output", old_git)
	assert checkout_of(repository / "project") == Checkout(
		repository, repository / ".git", linked=False
	)
	assert checkout_of(linked / "project") == Checkout(linked, repository / ".git", linked=True)
	assert main_worktree(linked / "project") == repository / "project"


@pytest.mark.skipif(sys.platform == "win32", reason="Windows allows no newline in a name")
def test_a_path_that_git_prints_over_several_lines_has_no_checkout(tmp_path: Path) -> None:
	if shutil.which("git") is None:  # pragma: no cover — only hermetic builds lack git
		pytest.skip("needs a real git repository")
	assert checkout_of(create_repository(tmp_path / "two\nlines")) is None


def test_a_removed_worktree_belongs_to_the_checkout_that_held_it(repository: Path) -> None:
	linked = add_worktree(repository, repository / "worktrees" / "agent-1")
	git(repository, "worktree", "remove", str(linked))
	assert counterpart(repository / "project", linked) == repository / "project"


def test_a_directory_outside_git_has_no_checkout(tmp_path: Path) -> None:
	assert checkout_of(tmp_path) is None
	assert counterpart(tmp_path, tmp_path) is None
	assert main_worktree(tmp_path) is None
	assert worktree_names(tmp_path) == frozenset()


def test_a_bare_repository_has_no_checkout(repository: Path, tmp_path: Path) -> None:
	git(repository, "clone", "--bare", str(repository), str(tmp_path / "bare.git"))
	assert checkout_of(tmp_path / "bare.git") is None


def test_a_work_tree_configured_elsewhere_does_not_hold_the_path(
	repository: Path, tmp_path: Path
) -> None:
	(tmp_path / "elsewhere").mkdir()
	git(repository, "config", "core.worktree", str(tmp_path / "elsewhere"))
	assert checkout_of(repository) is None


def test_without_git_on_path_there_is_no_checkout(
	repository: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	def missing(*args: object, **kwargs: object) -> None:
		raise FileNotFoundError("git")

	monkeypatch.setattr(subprocess, "run", missing)
	assert checkout_of(repository) is None


def test_counterpart_maps_the_project_between_checkouts(repository: Path, tmp_path: Path) -> None:
	linked = add_worktree(repository, tmp_path / "linked")
	other = add_worktree(repository, tmp_path / "other")
	project = repository / "project"
	assert counterpart(project, project) == project
	assert counterpart(project, linked) == linked / "project"
	assert counterpart(project, linked / "project" / "tasks.py") == linked / "project"
	assert counterpart(linked / "project", repository) == project
	assert counterpart(linked / "project", other / "new" / "file.py") == other / "project"


def test_counterpart_refuses_an_unrelated_repository(repository: Path, tmp_path: Path) -> None:
	unrelated = create_repository(tmp_path / "unrelated")
	assert counterpart(repository / "project", unrelated) is None
	assert counterpart(repository / "project", tmp_path) is None


def test_main_worktree_maps_the_project_out_of_a_linked_worktree(
	repository: Path, tmp_path: Path
) -> None:
	linked = add_worktree(repository, tmp_path / "linked")
	assert main_worktree(linked / "project") == repository / "project"
	assert main_worktree(repository / "project") is None


def test_a_bare_main_repository_is_no_main_worktree(repository: Path, tmp_path: Path) -> None:
	bare = tmp_path / "bare.git"
	git(repository, "clone", "--bare", str(repository), str(bare))
	linked = add_worktree(bare, tmp_path / "linked")
	assert checkout_of(linked) == Checkout(linked, bare.resolve(), linked=True)
	assert main_worktree(linked) is None


def test_worktree_names_from_any_worktree(repository: Path, tmp_path: Path) -> None:
	linked = add_worktree(repository, tmp_path / "agent-1")
	add_worktree(repository, tmp_path / "agent-2")
	names = frozenset({"main", "agent-1", "agent-2"})
	assert worktree_names(repository / "project") == names
	assert worktree_names(linked) == names


def test_inherited_git_variables_do_not_redirect_the_lookup(
	repository: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	unrelated = create_repository(tmp_path / "unrelated")
	monkeypatch.setenv("GIT_DIR", str(unrelated / ".git"))
	monkeypatch.setenv("GIT_WORK_TREE", str(unrelated))
	assert checkout_of(repository) == Checkout(repository, repository / ".git", linked=False)
	assert worktree_names(repository) == frozenset({"main"})


def test_a_fresh_worktree_has_no_work_of_its_own(repository: Path, tmp_path: Path) -> None:
	detached = add_worktree(repository, tmp_path / "detached")
	git(repository, "worktree", "add", "-b", "feat/x", str(tmp_path / "branched"))
	assert not has_own_work(detached / "project")
	assert not has_own_work(tmp_path / "branched")


@pytest.mark.parametrize("branch", [(), ("-b", "feat/x")])
def test_uncommitted_and_committed_changes_are_own_work(
	repository: Path, tmp_path: Path, branch: tuple[str, ...]
) -> None:
	linked = tmp_path / "linked"
	git(repository, "worktree", "add", *(branch or ("--detach",)), str(linked))
	(linked / "new.txt").write_text("new", encoding="utf-8")
	assert has_own_work(linked / "project")
	git(linked, "add", ".")
	git(linked, "commit", "-m", "new")
	assert has_own_work(linked / "project")


def test_the_commits_a_worktree_started_from_are_not_its_own(
	repository: Path, tmp_path: Path
) -> None:
	git(repository, "checkout", "--detach")
	git(repository, "commit", "--allow-empty", "-m", "parent")
	linked = add_worktree(repository, tmp_path / "linked")
	assert not has_own_work(linked)
	git(linked, "commit", "--allow-empty", "-m", "mine")
	assert has_own_work(linked)
	git(linked, "commit", "--allow-empty", "--amend", "-m", "amended")
	assert has_own_work(linked)
	git(linked, "reset", "--hard", "HEAD~1")
	assert not has_own_work(linked)


@pytest.mark.parametrize("nested", [("--detach",), ("-b", "nested")])
def test_a_commit_is_still_its_own_when_another_worktree_starts_from_it(
	repository: Path, tmp_path: Path, nested: tuple[str, ...]
) -> None:
	linked = add_worktree(repository, tmp_path / "linked")
	git(linked, "commit", "--allow-empty", "-m", "mine")
	git(linked, "worktree", "add", *nested, str(tmp_path / "nested"))
	assert has_own_work(linked)
	assert not has_own_work(tmp_path / "nested")


def test_only_the_commits_of_its_own_count_after_a_rebase(repository: Path, tmp_path: Path) -> None:
	linked = add_worktree(repository, tmp_path / "linked")
	git(repository, "commit", "--allow-empty", "-m", "upstream")
	git(repository, "clone", "--bare", str(repository), str(tmp_path / "origin.git"))
	git(repository, "remote", "add", "origin", str(tmp_path / "origin.git"))
	git(repository, "fetch", "origin")
	git(linked, "rebase", "origin/main")
	assert not has_own_work(linked)
	git(linked, "reset", "--hard", "HEAD~1")
	(linked / "mine.txt").write_text("mine")
	git(linked, "add", ".")
	git(linked, "commit", "-m", "mine")
	git(linked, "rebase", "origin/main")
	assert has_own_work(linked)


def test_a_worktree_without_a_reflog_counts_as_having_work(
	repository: Path, tmp_path: Path
) -> None:
	git(repository, "config", "core.logAllRefUpdates", "false")
	assert has_own_work(add_worktree(repository, tmp_path / "linked"))


def test_pushing_a_branch_leaves_its_commits_its_own(repository: Path, tmp_path: Path) -> None:
	git(repository, "clone", "--bare", str(repository), str(tmp_path / "origin.git"))
	git(repository, "remote", "add", "origin", str(tmp_path / "origin.git"))
	git(repository, "checkout", "-b", "feat/x")
	git(repository, "commit", "--allow-empty", "-m", "mine")
	git(repository, "push", "origin", "feat/x")
	assert has_own_work(repository)
	git(repository, "push", "origin", "feat/x:other")
	assert not has_own_work(repository)


def test_work_outside_git_counts_as_own(tmp_path: Path) -> None:
	assert has_own_work(tmp_path)


def test_work_before_the_first_commit_counts_as_own(repository: Path) -> None:
	unborn = repository.parent / "unborn"
	unborn.mkdir()
	git(unborn, "init", "-b", "main")
	assert has_own_work(unborn)
