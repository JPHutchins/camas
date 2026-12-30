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
		(Task("t {paths}", cwd="..", paths="."), ["t a.py"]),
	],
)
def test_a_nested_project_with_a_task_that_starts_in_the_root(
	project: Path, task: Task, commands: list[str]
) -> None:
	nested = rebase_tree(task, PurePosixPath("web"), "web", is_root=True)
	assert isinstance(nested, Task)
	assert _commands(project, nested, "a.py") == commands


def _folders(changed: tuple[str, ...]) -> tuple[str, ...]:
	return tuple(dict.fromkeys(path.rpartition("/")[0] for path in changed)) or (".",)


def _with_a_value(changed: tuple[str, ...]) -> tuple[str, ...]:
	return ("--level", "strict", *(changed or (".",)))


@pytest.mark.parametrize(
	("task", "file", "folder"),
	[
		(Task("t {paths}", cwd=".."), "t project/web/b.py", "t project/web"),
		(Task("make", cwd=".."), "make", "make"),
		(Task("t {paths}", cwd="..", paths="."), "t project/web/b.py", "t project/web"),
		(Task("t {paths}", cwd="..", paths=PYTHON), "t project/web/b.py", "t project/web"),
		(Task("t {paths}", cwd="..", paths="web"), "t project/web/b.py", "t project/web"),
		(Task("t {paths}", cwd="..", paths=lambda _: (".",)), "t .", "t ."),
		(
			Task("t {paths}", cwd="..", paths=_folders),
			"t project/web",
			"t project/web project/web/deep",
		),
		(
			Task("t {paths}", cwd="..", paths=_with_a_value),
			"t --level strict project/web/b.py",
			"t --level strict project/web/b.py project/web/deep/c.py",
		),
		(Task("t {paths}", cwd="..", paths="tools"), None, None),
		(Task("t {paths}", cwd="..", paths="../elsewhere"), None, None),
	],
)
def test_a_task_that_starts_above_its_project_runs_for_a_change_in_there(
	project: Path, task: Task, file: str | None, folder: str | None
) -> None:
	assert _commands(project, task, "web/b.py") == ([] if file is None else [file])
	assert _commands(project, task, "web") == ([] if folder is None else [folder])


def test_a_file_that_looks_like_an_option_is_named_from_above_the_project(project: Path) -> None:
	write_files(project, "-a.py")
	assert _commands(project, Task("t {paths}", cwd=".."), "./-a.py") == ["t project/-a.py"]


@pytest.mark.parametrize("cwd", ["..", "../.."])
def test_fixers_clash_from_above_the_project(project: Path, cwd: str) -> None:
	assert "both cover 'web/b.py'" in _warnings(project, cwd)


@pytest.mark.parametrize(
	("task", "commands"),
	[
		(Task("t {paths}", paths="tools/../web"), ["t web/b.py"]),
		(Task("make", when="tools/../web"), ["make"]),
		(Task("make", when=("docs", "tools/../web")), ["make"]),
		(Task("make", cwd="tools", when="tools/.."), ["make"]),
		(Task("make", when="web/../tools"), []),
	],
)
def test_paths_and_when_lead_through_a_parent_folder(
	project: Path, task: Task, commands: list[str]
) -> None:
	assert _commands(project, task, "web/b.py") == commands


@needs_links
@pytest.mark.parametrize(
	("task", "commands"),
	[
		(Task("t {paths}", paths="inside"), ["t web/deep/c.py"]),
		(Task("t {paths}", paths="deeplink"), ["t web/deep/c.py"]),
		(Task("t {paths}", cwd="inside", paths="deep"), ["t deep/c.py"]),
		(Task("make", when="deeplink"), ["make"]),
		(Task("make", when=("docs", "inside")), ["make"]),
		(Task("make", when="outside"), []),
	],
)
def test_paths_and_when_lead_through_a_link(linked: Path, task: Task, commands: list[str]) -> None:
	assert _commands(linked, task, "web/deep/c.py") == commands


def test_a_scope_with_the_name_of_a_folder_around_the_cwd_is_read_from_the_cwd(
	project: Path,
) -> None:
	write_files(project, "web/deep/web/d.py")
	task = Task("t {paths}", cwd="web/deep", paths="web")
	assert _commands(project, task) == ["t web"]
	assert _commands(project, task, "web/deep/web/d.py") == ["t web/d.py"]
	assert _commands(project, task, "web/deep/c.py") == []


def test_a_value_with_the_name_of_a_folder_around_the_cwd_stays(project: Path) -> None:
	def with_a_value(changed: tuple[str, ...]) -> tuple[str, ...]:
		return ("-p", "web", *(changed or (".",)))

	task = Task("t {paths}", cwd="web/deep", paths=with_a_value)
	assert _commands(project, task) == ["t -p web ."]
	assert _commands(project, task, "web/deep/c.py") == ["t -p web c.py"]


@needs_links
@pytest.mark.parametrize("when", ["web/dangling", "inside/dangling"])
def test_a_when_that_names_a_link_without_a_target(linked: Path, when: str) -> None:
	(linked / "web/dangling").symlink_to("nowhere")
	assert _commands(linked, Task("make", when=when), "web/dangling") == ["make"]


@needs_links
def test_a_link_in_a_changed_folder_counts_as_it_is_written(project: Path) -> None:
	(project / "web/link.py").symlink_to("../a.py")
	task = Task("t {paths}", paths="web/link.py")
	assert _commands(project, task, "web") == ["t web/link.py"]
	assert _commands(project, task, "a.py") == ["t a.py"]
	assert _commands(project, task, "a.py", "web") == ["t web/link.py"]
	assert _commands(project, Task("make", when="web/link.py"), "web") == ["make"]


@needs_links
def test_a_link_in_the_root_is_no_folder_in_the_cwd(project: Path) -> None:
	(project / "deep").symlink_to("tools")
	task = Task("t {paths}", cwd="web", paths="deep")
	assert _commands(project, task) == _commands(project, task, "web") == ["t deep"]
	assert _commands(project, task, "web/deep/c.py") == ["t deep/c.py"]


@needs_links
@pytest.mark.parametrize("paths", ["inside", "tools/../web"])
def test_fixers_clash_where_paths_leads(linked: Path, paths: str) -> None:
	fixer = Task("fix {paths}", name="fix", mutates=True, paths=PYTHON)
	other = Task("lint {paths}", name="lint", paths=paths)
	(warning,) = mutation_warnings((Parallel(fixer, other),), linked)
	assert "both cover 'web/b.py'" in warning


def test_fixers_with_an_absolute_cwd_are_checked_in_a_nested_project(project: Path) -> None:
	fixer = Task("fix {paths}", name="fix", mutates=True, cwd=project / "web/deep", paths=".")
	other = Task("lint {paths}", name="lint", cwd="deep", paths=PYTHON)
	nested = rebase_tree(Parallel(fixer, other), PurePosixPath("web"), "web", is_root=True)
	warnings = "\n".join(mutation_warnings((nested,), project))
	assert "covers everything in its folder" in warnings
	assert "both cover 'web/deep/c.py'" in warnings


def test_a_relative_cwd_outside_the_project_gets_no_file(project: Path) -> None:
	assert _commands(project, Task("t {paths}", cwd="../elsewhere", when="."), "a.py") == []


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
