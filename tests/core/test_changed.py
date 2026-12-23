# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import sys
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


def test_a_deleted_file_outside_the_project_is_left_out(repository: Path) -> None:
	(repository / "gone.py").unlink()
	assert to_changed(["../gone.py", "app/c.ts"], repository / "web") == ("app/c.ts",)
	assert to_changed(["../gone.py"], repository / "web") is None


@pytest.mark.skipif(sys.platform == "win32", reason="no such name on Windows")
def test_a_deleted_name_can_look_like_pathspec_magic(repository: Path) -> None:
	write_files(repository, ":x.py")
	git(repository, "add", ".")
	git(repository, "commit", "-m", "x")
	git(repository, "rm", "./:x.py")
	assert repr(to_changed([":x.py"], repository)) == repr((Deleted(":x.py"),))


def test_a_path_that_is_too_long_is_missing(tmp_path: Path) -> None:
	with pytest.raises(ValueError, match="no such file or folder"):
		to_changed(["x" * 5000 + "/a.py"], tmp_path)


@pytest.mark.skipif(sys.platform == "win32", reason="needs a privilege on Windows")
def test_a_link_without_a_target_counts_as_changed(project: Path) -> None:
	(project / "link").symlink_to("nowhere")
	assert repr(to_changed(["link", "src/a.py"], project)) == repr((Deleted("link"), "src/a.py"))


def test_a_folder_in_a_hook_event_is_no_edit(project: Path) -> None:
	assert to_changed([".", "src", "src/a.py"], project, source="event") == ("src/a.py",)
	assert to_changed([str(project)], project, source="event") is None


def test_a_file_deleted_in_an_earlier_commit_is_refused_with_a_hint(repository: Path) -> None:
	git(repository, "rm", "gone.py")
	git(repository, "commit", "-m", "delete")
	with pytest.raises(
		ValueError, match=r"gone\.py; leave out a file that was deleted in an earlier"
	):
		to_changed(["gone.py"], repository)


def test_a_path_with_no_folder_that_exists_is_missing(
	project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	def no_folder(_path: Path) -> bool:
		return False

	monkeypatch.setattr("os.path.isdir", no_folder)
	with pytest.raises(ValueError, match="no such file or folder"):
		to_changed(["typo"], project)
