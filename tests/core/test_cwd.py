# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

"""A scoped run goes by the folder that a command really starts in."""

from __future__ import annotations

import sys
from pathlib import Path, PurePosixPath

import pytest

from camas import Parallel, Pipe, Task, by_suffix
from camas.core.changed import to_changed
from camas.core.execution import run
from camas.core.matrix import expand_matrix
from camas.core.mutation_warnings import mutation_warnings
from camas.core.scope import scope_to_changed, scoped_leaves
from camas.core.timings import observed
from camas.main.compose.rebase import rebase_tree

from ..repositories import write_files

PYTHON = by_suffix((".py",))
needs_links = pytest.mark.skipif(sys.platform == "win32", reason="needs a privilege on Windows")


@pytest.fixture
def project(tmp_path: Path) -> Path:
	root = tmp_path.resolve() / "project"
	write_files(root, "a.py", "web/b.py", "web/deep/c.py", "tools/t.py", "../elsewhere/o.py")
	return root


@pytest.fixture
def linked(project: Path) -> Path:
	(project / "inside").symlink_to("web")
	(project / "deeplink").symlink_to("web/deep")
	(project / "outside").symlink_to(project.parent / "elsewhere")
	return project


def _cwd(project: Path, written: str) -> str:
	return written.replace("<project>", project.as_posix())


def _commands(root: Path, task: Task, *paths: str) -> list[object]:
	changed = to_changed(paths, root)
	assert changed is not None
	return [scoped.cmd for _, scoped in scoped_leaves(expand_matrix(task), changed)]


def _assert_starts_at_the_root(project: Path, cwd: str) -> None:
	for paths in (".", PYTHON):
		task = Task("t {paths}", cwd=cwd, paths=paths)
		for path in ("a.py", "web/b.py", "web", "tools"):
			assert _commands(project, task, path) == [f"t {path}"]
	assert _commands(project, Task("make", cwd=cwd), "a.py") == ["make"]


def _assert_starts_in_web(project: Path, cwd: str) -> None:
	for paths in (".", PYTHON):
		task = Task("t {paths}", cwd=cwd, paths=paths)
		assert _commands(project, task, "web/b.py") == ["t b.py"]
		assert _commands(project, task, "web") == ["t ."]
		assert _commands(project, task, "web/deep") == ["t deep"]
		assert _commands(project, task, "a.py") == []
		assert _commands(project, task, "tools") == []
	make = Task("make", cwd=cwd)
	assert _commands(project, make, "web/b.py") == _commands(project, make, "web") == ["make"]
	assert _commands(project, make, "a.py") == _commands(project, make, "tools") == []


@pytest.mark.parametrize("cwd", ["tools/..", "web/deep/../..", "<project>", "<project>/tools/.."])
def test_a_cwd_that_leads_back_to_the_project_folder(project: Path, cwd: str) -> None:
	_assert_starts_at_the_root(project, _cwd(project, cwd))


@pytest.mark.parametrize("cwd", ["web", "tools/../web", "<project>/web", "<project>/tools/../web"])
def test_a_cwd_that_leads_into_a_folder(project: Path, cwd: str) -> None:
	_assert_starts_in_web(project, _cwd(project, cwd))


@needs_links
@pytest.mark.parametrize("cwd", ["inside", "<project>/inside", "deeplink/.."])
def test_a_cwd_that_leads_through_a_link(linked: Path, cwd: str) -> None:
	_assert_starts_in_web(linked, _cwd(linked, cwd))


def _assert_counts_as_written(project: Path, cwd: str, expected: list[str]) -> None:
	assert _commands(project, Task("t {paths}", cwd=cwd), "a.py") == expected
	assert len(_commands(project, Task("make", cwd=cwd), "a.py")) == len(expected)


@pytest.mark.parametrize(
	("cwd", "commands"), [("../elsewhere", []), ("<project>/../elsewhere", ["t a.py"])]
)
def test_a_cwd_outside_the_project_counts_as_written(
	project: Path, cwd: str, commands: list[str]
) -> None:
	_assert_counts_as_written(project, _cwd(project, cwd), commands)


@needs_links
def test_a_link_out_of_the_project_counts_as_written(linked: Path) -> None:
	_assert_counts_as_written(linked, "outside", [])


def test_the_command_starts_in_the_cwd_as_written(project: Path) -> None:
	for cwd in (Path("tools/.."), project / "tools/.."):
		scoped = scope_to_changed(
			expand_matrix(Task("t {paths}", cwd=cwd)), to_changed(["a.py"], project) or ()
		)
		assert isinstance(scoped, Task)
		assert scoped.cwd == cwd


@pytest.mark.parametrize("cwd", ["web", "<project>/web"])
async def test_a_pipe_whose_last_stage_drops_out_is_decided_by_the_others(
	project: Path, cwd: str
) -> None:
	fails = Task((sys.executable, "-c", "raise SystemExit(1)"), cwd=_cwd(project, cwd))
	pipe = expand_matrix(Pipe(Task((sys.executable, "-c", "")), fails))
	for path, returncode in (("web/b.py", 1), ("a.py", 0)):
		scoped = scope_to_changed(pipe, to_changed([path], project) or ())
		assert scoped is not None
		assert (await run(scoped, base=project)).returncode == returncode


@pytest.mark.parametrize(
	("task", "commands"),
	[
		(Task("t {paths}", cwd=".."), ["t a.py"]),
		(Task("make", cwd=".."), ["make"]),
		(Task("t {paths}", cwd="..", paths="."), []),
	],
)
def test_a_nested_project_with_a_task_that_starts_in_the_root(
	project: Path, task: Task, commands: list[str]
) -> None:
	nested = rebase_tree(task, PurePosixPath("web"), "web", is_root=True)
	assert isinstance(nested, Task)
	assert _commands(project, nested, "a.py") == commands


@pytest.mark.parametrize(
	"task",
	[
		Task("t {paths}", paths="tools/.."),
		Task("make", when="tools/.."),
		Task("make", cwd="web", when="tools/.."),
	],
)
def test_paths_and_when_count_as_they_are_written(project: Path, task: Task) -> None:
	assert _commands(project, task, "web/b.py") == []


@pytest.mark.parametrize(("cwd", "scope"), [("tools/..", 4), ("tools/../web", 2)])
def test_a_folder_is_timed_by_the_files_in_the_real_cwd(
	project: Path, cwd: str, scope: int
) -> None:
	write_files(project, "web/deep/z.ts")
	task = Task("t {paths}", cwd=cwd, paths=PYTHON)
	keys = observed(None, expand_matrix(task), to_changed(["web", "tools"], project) or ())
	assert keys.identities is not None
	assert [key.scope for key in keys.identities] == [scope]


def _warnings(project: Path, cwd: str) -> str:
	fixer = Task("fix {paths}", name="fix", mutates=True, cwd=cwd, paths=PYTHON)
	other = Task("lint {paths}", name="lint", cwd="web", paths=PYTHON)
	return "\n".join(mutation_warnings((Parallel(fixer, other),), project))


@pytest.mark.parametrize("cwd", ["tools/..", "web/../web", "<project>", "<project>/web"])
def test_fixers_clash_in_the_folder_they_start_in(project: Path, cwd: str) -> None:
	assert "both cover 'web/b.py'" in _warnings(project, _cwd(project, cwd))


@needs_links
@pytest.mark.parametrize("cwd", ["inside", "deeplink/.."])
def test_fixers_clash_through_a_link(linked: Path, cwd: str) -> None:
	assert "both cover 'web/b.py'" in _warnings(linked, cwd)


def test_fixers_outside_the_project_do_not_clash(project: Path) -> None:
	assert _warnings(project, (project.parent / "elsewhere").as_posix()) == ""


@pytest.mark.parametrize("cwd", ["web", "tools/../web", "<project>/web"])
def test_a_fixer_that_covers_everything_in_the_folder_it_starts_in(project: Path, cwd: str) -> None:
	fixer = Task("fix {paths}", mutates=True, cwd=_cwd(project, cwd), paths="web")
	assert "covers everything in its folder" in "\n".join(mutation_warnings((fixer,), project))
