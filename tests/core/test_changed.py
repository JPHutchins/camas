# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

from pathlib import PurePosixPath
from typing import TYPE_CHECKING

import pytest

from camas import Parallel, Task, by_suffix
from camas.core.changed import Deleted, to_changed
from camas.core.matrix import expand_matrix
from camas.core.scope import scoped_leaves
from camas.core.timings import observed
from camas.main.compose.rebase import rebase_tree

from ..repositories import git, track_files, write_files

if TYPE_CHECKING:
	from pathlib import Path

	from camas.v0.task import TaskNode


@pytest.fixture
def project(tmp_path: Path) -> Path:
	write_files(tmp_path, "src/a.py", "web/app/c.ts", "web/d.md", "gone.py", "old/e.py")
	return tmp_path.resolve()


@pytest.fixture
def repository(project: Path) -> Path:
	track_files(project, ".")
	git(project, "commit", "-m", "init")
	return project


def _commands(root: Path, node: TaskNode, *paths: str) -> list[object]:
	changed = to_changed(paths, root)
	assert changed is not None
	return [scoped.cmd for _, scoped in scoped_leaves(expand_matrix(node), changed)]


_PYTHON = Task("ruff {paths}", paths=by_suffix((".py",)))


@pytest.mark.parametrize(
	("task", "paths", "commands"),
	[
		pytest.param(Task("t {paths}", paths="src"), ["src"], ["t src"], id="folder-for-a-prefix"),
		pytest.param(Task("t {paths}"), ["src"], ["t src"], id="folder-for-the-default"),
		pytest.param(
			Task("t {paths}", paths="web/app"),
			["web"],
			["t web/app"],
			id="prefix-inside-the-folder",
		),
		pytest.param(
			Task("t {paths}", paths="web/app"),
			["web", "web/app/c.ts"],
			["t web/app"],
			id="no-file-of-a-folder-that-is-there",
		),
		pytest.param(Task("t", when="web/app"), ["web"], ["t"], id="when-inside-the-folder"),
		pytest.param(
			Task("t", when=("docs", "web/app")), ["web"], ["t"], id="one-when-inside-the-folder"
		),
		pytest.param(Task("t", when="web/app"), ["src"], [], id="when-outside-the-folder"),
		pytest.param(
			Parallel(_PYTHON, Task("t {paths}", paths="src"), Task("t", when="docs")),
			["web", "."],
			["ruff .", "t src", "t"],
			id="project-folder-is-a-full-run",
		),
		pytest.param(
			Task("t {paths}", cwd="web/app"), ["web"], ["t ."], id="folder-that-holds-the-cwd"
		),
		pytest.param(
			Task("t {paths}", cwd="web"), ["web/app", "src"], ["t app"], id="folder-in-the-cwd"
		),
		pytest.param(
			Task("t {paths}", cwd="web", paths="src", when="src"),
			["src"],
			["t src"],
			id="folder-for-a-prefix-outside-the-cwd",
		),
	],
)
def test_a_folder_reaches_the_scopes_in_it_and_around_it(
	project: Path, task: TaskNode, paths: list[str], commands: list[str]
) -> None:
	assert _commands(project, task, *paths) == commands


def test_the_project_folder_is_timed_as_a_full_run(project: Path) -> None:
	assert observed(None, _PYTHON, to_changed(["."], project) or ()).scope == 0


def test_a_deleted_file_counts_as_changed_but_no_tool_gets_it(repository: Path) -> None:
	(repository / "gone.py").unlink()
	check = Parallel(_PYTHON, Task("t {paths}"), Task("cargo", when="gone.py"))
	assert _commands(repository, check, "gone.py") == ["cargo"]
	assert _commands(repository, check, "gone.py", "src/a.py") == [
		"ruff src/a.py",
		"t src/a.py",
		"cargo",
	]


def test_git_knows_what_was_deleted(repository: Path) -> None:
	git(repository, "rm", "-r", "gone.py", "old")
	write_files(repository, "staged.py")
	git(repository, "add", "staged.py")
	(repository / "staged.py").unlink()
	assert repr(to_changed(["gone.py", "old", "staged.py"], repository)) == repr(
		(Deleted("gone.py"), Deleted("old/e.py"), Deleted("staged.py"))
	)


def test_a_file_deleted_from_a_nested_repository_is_deleted(repository: Path) -> None:
	nested = repository / "libs" / "sub"
	write_files(nested, "a.py")
	track_files(nested, ".")
	(nested / "a.py").unlink()
	assert repr(to_changed(["libs/sub/a.py"], repository)) == repr((Deleted("libs/sub/a.py"),))


def test_a_deletion_is_no_full_run_for_a_subproject(repository: Path) -> None:
	(repository / "gone.py").unlink()
	fix = rebase_tree(_PYTHON, PurePosixPath("web"), "web", is_root=True)
	write_files(repository, "web/f.py")
	git(repository, "add", ".")
	(repository / "web/f.py").unlink()
	assert _commands(repository, fix, "web/f.py", "src/a.py") == []


def test_a_deletion_runs_a_scope_that_names_another_target(repository: Path) -> None:
	(repository / "gone.py").unlink()
	tests = Task("pytest {paths}", paths=lambda _: ("tests",))
	assert _commands(repository, tests, "gone.py") == ["pytest tests"]
