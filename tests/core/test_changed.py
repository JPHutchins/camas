# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import sys
from pathlib import PurePosixPath
from typing import TYPE_CHECKING

import pytest

from camas import Parallel, Task, by_suffix
from camas.core.changed import Deleted, File, files_in, to_changed
from camas.core.matrix import expand_matrix
from camas.core.scope import files_kept, scoped_leaves
from camas.core.timings import TaskTiming, estimate, observed
from camas.main.compose.rebase import rebase_tree

from ..repositories import git, track_files, write_files

if TYPE_CHECKING:
	from pathlib import Path

	from camas.v0.task import PathScope, TaskNode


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
			[],
			id="folder-for-a-prefix-that-is-read-from-the-cwd",
		),
		pytest.param(_PYTHON, ["src"], ["ruff src"], id="folder-for-a-function"),
		pytest.param(_PYTHON, ["web"], [], id="folder-without-a-file-of-the-function"),
		pytest.param(
			Task("t {paths}", paths=by_suffix((".ts", ".md"), default=("web/app", "web/d.md"))),
			["web"],
			["t web/app web/d.md"],
			id="parts-of-the-full-run-in-the-folder",
		),
		pytest.param(
			Task("t {paths}", paths=by_suffix((".ts", ".md"), default=("web/app",))),
			["web"],
			["t web/app/c.ts web/d.md"],
			id="files-where-the-full-run-covers-only-some",
		),
		pytest.param(
			Task("t {paths}", paths=lambda c: c or ("web/app/c.ts", "web/d.md")),
			["web"],
			["t web/app/c.ts web/d.md"],
			id="files-where-the-full-run-gets-files",
		),
		pytest.param(
			Task("t {paths}", paths=lambda c: ("--only", *c) if c else (".",)),
			["src"],
			["t --only src/a.py"],
			id="files-beside-an-option",
		),
		pytest.param(
			_PYTHON, ["src", "src/a.py", "gone.py"], ["ruff src gone.py"], id="folder-and-files"
		),
		pytest.param(
			Task("t {paths}", cwd="web", paths=by_suffix((".ts",))),
			["web/app", "src"],
			["t app"],
			id="folder-in-the-cwd-for-a-function",
		),
		pytest.param(
			Task("t {paths}", cwd="web/app", paths=by_suffix((".ts", ".md"))),
			["web"],
			["t ."],
			id="folder-that-holds-the-cwd-for-a-function",
		),
		pytest.param(
			Task("t {paths}", cwd="web", paths=by_suffix((".py",), default=("src",)), when="src"),
			["src"],
			[],
			id="files-of-a-folder-outside-the-cwd",
		),
		pytest.param(
			Task("t {paths}", cwd="web", paths=by_suffix((".ts",), default=("app",))),
			["web/app"],
			["t app"],
			id="folder-for-a-default-in-the-cwd",
		),
		pytest.param(
			Task("t", when=lambda c: "web/d.md" in c), ["web"], ["t"], id="when-function-gets-files"
		),
		pytest.param(
			Task("t", when=lambda c: "web/d.md" in c), ["src"], [], id="when-function-says-no"
		),
	],
)
def test_a_folder_reaches_the_scopes_in_it_and_around_it(
	project: Path, task: TaskNode, paths: list[str], commands: list[str]
) -> None:
	assert _commands(project, task, *paths) == commands


@pytest.mark.parametrize("absolute", [False, True])
@pytest.mark.parametrize(
	("folder", "when", "commands"),
	[
		("src", "src", []),
		("src", None, []),
		("web", "src", []),
		("web", None, ["ruff ."]),
		("web/src", None, ["ruff src"]),
	],
)
def test_a_cwd_that_has_a_folder_of_the_same_name(
	project: Path, absolute: bool, folder: str, when: str | None, commands: list[str]
) -> None:
	write_files(project, "web/src/b.py")
	cwd = project / "web" if absolute else "web"
	task = Task("ruff {paths}", cwd=cwd, paths=by_suffix((".py",)), when=when)
	assert _commands(project, task, folder) == commands


@pytest.mark.parametrize("absolute", [False, True])
@pytest.mark.parametrize("paths", [None, ".", "web", by_suffix((".ts", ".py"))])
def test_a_task_gets_only_the_files_below_its_cwd(
	project: Path, absolute: bool, paths: str | PathScope | None
) -> None:
	cwd = project / "web" if absolute else "web"
	task = Task("t {paths}", cwd=cwd, paths=paths, when=".")
	assert _commands(project, task, "web/app/c.ts", "src/a.py") == ["t app/c.ts"]
	assert _commands(project, task, "web/app", "src") == ["t app"]
	assert _commands(project, task, "src/a.py") == _commands(project, task, "src") == []


def test_a_prefix_outside_the_cwd_is_read_from_the_cwd_as_in_a_full_run(project: Path) -> None:
	write_files(project, "web/src/b.py")
	task = Task("t {paths}", cwd="web", paths="src")
	assert _commands(project, task) == ["t src"]
	assert _commands(project, task, "web/src/b.py") == ["t src/b.py"]
	assert _commands(project, task, "web") == ["t src"]
	assert _commands(project, task, "web/d.md", "src/a.py") == []


def _another_target(_changed: tuple[str, ...]) -> tuple[str, ...]:
	return ("tests",)


def _paths_from_the_cwd(changed: tuple[str, ...]) -> tuple[str, ...]:
	return tuple(f"../{path}" for path in changed)


def _derived_targets(changed: tuple[str, ...]) -> tuple[str, ...]:
	return tuple(path if path.endswith(".py") else "web/tests" for path in changed)


def _with_an_option(changed: tuple[str, ...]) -> tuple[str, ...]:
	return ("--only", *changed)


def _with_an_option_and_its_value(changed: tuple[str, ...]) -> tuple[str, ...]:
	return ("--config", "x.toml", *changed)


@pytest.mark.parametrize(
	("paths", "outside", "both"),
	[
		pytest.param(_another_target, ["t tests"], ["t tests"], id="another-target"),
		pytest.param(
			_paths_from_the_cwd,
			["t ../src/a.py"],
			["t ../src/a.py ../web/d.md"],
			id="paths-from-the-cwd",
		),
		pytest.param(_derived_targets, [], ["t tests"], id="a-target-for-the-file-in-the-cwd"),
		pytest.param(_with_an_option, [], ["t --only d.md"], id="only-an-option-is-left"),
		pytest.param(
			_with_an_option_and_its_value,
			[],
			["t --config x.toml d.md"],
			id="only-an-option-and-its-value-are-left",
		),
	],
)
def test_a_function_sees_what_changed_outside_the_cwd_with_a_when_of_its_own(
	project: Path, paths: PathScope, outside: list[str], both: list[str]
) -> None:
	task = Task("t {paths}", cwd="web", paths=paths, when=".")
	assert _commands(project, task, "src/a.py") == outside
	assert _commands(project, task, "src/a.py", "web/d.md") == both


@pytest.mark.parametrize("absolute", [False, True])
@pytest.mark.parametrize("outside", ["src", "src/a.py"])
def test_a_function_sees_only_what_is_below_the_cwd_without_a_when_of_its_own(
	project: Path, absolute: bool, outside: str
) -> None:
	def folders(changed: tuple[str, ...]) -> tuple[str, ...]:
		return tuple(dict.fromkeys(path.rpartition("/")[0] or "." for path in changed))

	task = Task("t {paths}", cwd=project / "web" if absolute else "web", paths=folders)
	assert _commands(project, task, "web/d.md", outside) == ["t ."]


def test_a_changed_folder_without_a_file_below_the_cwd_runs_no_option_alone(project: Path) -> None:
	(project / "web/empty").mkdir()
	task = Task("t {paths}", cwd="web/empty", paths=_with_an_option, when=".")
	assert _commands(project, task, "web") == []


def test_only_the_files_below_the_cwd_count_for_the_timing(project: Path) -> None:
	changed = to_changed(["web", "src"], project) or ()
	for paths in (None, by_suffix((".ts", ".md", ".py"))):
		task = Task("t {paths}", cwd="web", paths=paths, when=".")
		assert files_kept(task, changed) == {"web/app/c.ts", "web/d.md"}


def test_a_folder_of_a_subproject_without_files_is_no_full_run(project: Path) -> None:
	(project / "web/empty").mkdir()
	check = rebase_tree(
		Task("t {paths}", paths=lambda c: c or (".",), when="empty"),
		PurePosixPath("web"),
		"web",
		is_root=True,
	)
	assert _commands(project, check, "web/empty", "src/a.py") == []


@pytest.mark.parametrize("task", [_PYTHON, Task("t {paths}", paths="many/py")])
def test_a_folder_is_timed_by_the_files_that_the_scope_keeps(project: Path, task: Task) -> None:
	write_files(project, *(f"many/py/{n}.py" for n in range(5)), "many/a.ts", "many/b.ts")
	identities = observed(None, task, to_changed(["many"], project) or ()).identities
	assert identities is not None
	assert [key.scope for key in identities] == [8]
	assert estimate(task, {identities[0]: TaskTiming(1.0, 1)}, to_changed(["many"], project) or ())


@pytest.mark.parametrize("absolute", [False, True])
def test_a_folder_is_timed_by_the_files_in_the_cwd(project: Path, absolute: bool) -> None:
	task = Task("t {paths}", cwd=project / "web/app" if absolute else "web/app")
	assert files_kept(task, to_changed(["web"], project) or ()) == {"web/app/c.ts"}


def test_a_folder_has_the_files_that_git_tracks_or_would_add(repository: Path) -> None:
	write_files(repository, "src/new.py", "src/build/x.py", "src/sub/s.py", "src/sub/out.py")
	(repository / ".gitignore").write_text("build/\n", encoding="utf-8")
	(repository / "src/sub/.gitignore").write_text("out.py\n", encoding="utf-8")
	track_files(repository / "src/sub", "s.py")
	git(repository, "worktree", "add", "--detach", str(repository / "src/linked"))
	(repository / "src/a.py").unlink()
	assert files_in(repository, "src") == (
		"src/new.py",
		"src/sub/.gitignore",
		"src/sub/s.py",
	)
	assert files_in(repository, "src/build") == ()


def test_a_folder_has_the_files_of_a_submodule(
	repository: Path, tmp_path_factory: pytest.TempPathFactory
) -> None:
	library = tmp_path_factory.mktemp("library")
	write_files(library, "lib.py")
	track_files(library, ".")
	git(library, "commit", "-m", "init")
	git(
		repository,
		"-c",
		"protocol.file.allow=always",
		"submodule",
		"add",
		str(library),
		"src/module",
	)
	git(repository, "commit", "-m", "submodule")
	write_files(repository, "src/module/new.py")
	assert files_in(repository, "src") == (
		"src/a.py",
		"src/module/lib.py",
		"src/module/new.py",
	)
	git(repository, "submodule", "deinit", "--force", "src/module")
	assert files_in(repository, "src") == ("src/a.py",)


def test_a_folder_outside_git_leaves_out_what_is_vendored(
	project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	monkeypatch.setenv("PATH", "")
	write_files(project, "src/.venv/v.py", "src/node_modules/m.js", "src/z/b.py")
	assert files_in(project, "src") == ("src/a.py", "src/z/b.py")


def test_a_project_that_an_outer_repository_ignores_has_files(project: Path) -> None:
	track_files(project, "gone.py")
	(project / ".gitignore").write_text("web\n", encoding="utf-8")
	assert files_in(project / "web", "app") == ("app/c.ts",)


@pytest.mark.skipif(sys.platform == "win32", reason="needs a privilege on Windows")
def test_a_link_into_a_private_folder_is_left_out(project: Path) -> None:
	write_files(project, "private/x/a.py")
	(project / "src/link").symlink_to(project / "private/x")
	(project / "private").chmod(0)
	try:
		assert files_in(project, "src") == ("src/a.py",)
	finally:
		(project / "private").chmod(0o700)


def test_the_project_folder_is_not_listed(project: Path, monkeypatch: pytest.MonkeyPatch) -> None:
	monkeypatch.setattr("camas.core.changed.files_in", None)
	assert to_changed([".", "src/a.py"], project) == ()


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
		tuple(Deleted(path, repository) for path in ("gone.py", "old/e.py", "staged.py"))
	)


def test_a_file_deleted_from_a_nested_repository_is_deleted(repository: Path) -> None:
	nested = repository / "libs" / "sub"
	write_files(nested, "a.py")
	track_files(nested, ".")
	(nested / "a.py").unlink()
	assert repr(to_changed(["libs/sub/a.py"], repository)) == repr(
		(Deleted("libs/sub/a.py", repository),)
	)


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
	assert to_changed(["../gone.py", "app/c.ts"], repository / "web") == (
		File("app/c.ts", repository / "web"),
	)
	assert to_changed(["../gone.py"], repository / "web") is None


@pytest.mark.skipif(sys.platform == "win32", reason="no such name on Windows")
def test_a_deleted_name_can_look_like_pathspec_magic(repository: Path) -> None:
	write_files(repository, ":x.py")
	git(repository, "add", ".")
	git(repository, "commit", "-m", "x")
	git(repository, "rm", "./:x.py")
	assert repr(to_changed([":x.py"], repository)) == repr((Deleted(":x.py", repository),))


def test_a_path_that_is_too_long_is_missing(tmp_path: Path) -> None:
	with pytest.raises(ValueError, match="no such file or folder"):
		to_changed(["x" * 5000 + "/a.py"], tmp_path)


@pytest.mark.skipif(sys.platform == "win32", reason="needs a privilege on Windows")
def test_a_link_without_a_target_counts_as_changed(project: Path) -> None:
	(project / "link").symlink_to("nowhere")
	assert repr(to_changed(["link", "src/a.py"], project)) == repr(
		(Deleted("link", project), File("src/a.py", project))
	)


@pytest.mark.skipif(sys.platform == "win32", reason="needs a privilege on Windows")
def test_a_link_to_itself_counts_as_changed(project: Path) -> None:
	(project / "loop").symlink_to("loop")
	assert repr(to_changed(["loop"], project)) == repr((Deleted("loop", project),))


def test_a_folder_in_a_hook_event_is_no_edit(project: Path) -> None:
	assert to_changed([".", "src", "src/a.py"], project, source="event") == (
		File("src/a.py", project),
	)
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
