# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING

import pytest

from camas import Parallel, Pipe, Sequential, Task, by_glob, by_suffix
from camas.core.mutation_warnings import mutation_warnings
from camas.main.compose.rebase import rebase_tree
from tests.repositories import track_files, write_files

if TYPE_CHECKING:
	from camas.v0.task import PathScope, TaskNode

PYTHON = by_suffix((".py",))
FMT = Task("fmt {paths}", name="fmt", mutates=True, paths=PYTHON)
LINT = Task("lint {paths}", name="lint", paths=PYTHON)


def other(
	paths: str | PathScope | None = None, cwd: str | Path | None = None, when: str | None = None
) -> Task:
	return Task("lint {paths}", name="lint", paths=paths, cwd=cwd, when=when)


def with_an_option(changed: tuple[str, ...]) -> tuple[str, ...]:
	return ("--all", *changed)


def only_in_web(changed: tuple[str, ...]) -> tuple[str, ...]:
	return tuple(f"web/{PurePosixPath(c).relative_to('web')}" for c in changed)


def in_project(rel: str, node: TaskNode) -> TaskNode:
	return rebase_tree(node, PurePosixPath(rel), rel, is_root=True)


def overlaps(node: TaskNode, root: Path) -> list[str]:
	return [w for w in mutation_warnings((node,), root) if "at the same time" in w]


OVERLAPPING: dict[str, tuple[TaskNode, str]] = {
	"fixer-and-check": (Sequential("true", Parallel(LINT, FMT)), "api/a.py"),
	"stages-of-a-pipe": (Pipe(FMT, LINT), "api/a.py"),
	"folder": (Parallel(FMT, Sequential("true", other(paths="web/app"))), "web/app/c.py"),
	"cwd": (Parallel(FMT, Sequential(other(), cwd="web")), "web/app/c.py"),
	"its-own-when": (Parallel(FMT, other(cwd="web", when="api", paths=PYTHON)), "web/app/c.py"),
	"prefix-from-the-cwd": (
		Parallel(FMT, other(cwd="web", paths="app")),
		"web/app/c.py",
	),
	"one-cell": (
		Parallel(FMT, other(paths="{D}"), matrix={"D": ("no", "web")}),
		"web/app/c.py",
	),
	"nested-project": (Parallel(in_project("api", LINT), FMT), "api/a.py"),
	"axis-to-fill": (Parallel(FMT, LINT, matrix={"V": ()}), "api/a.py"),
}


@pytest.mark.parametrize(("node", "file"), OVERLAPPING.values(), ids=OVERLAPPING)
def test_overlap_names_a_file_that_both_tasks_cover(
	node: TaskNode, file: str, tmp_path: Path
) -> None:
	write_files(tmp_path, "api/a.py", "web/app/c.py", "web/d.json")
	assert [w.replace("api.lint", "lint") for w in overlaps(node, tmp_path)] == [
		f"tasks 'fmt' and 'lint' can run at the same time and both cover '{file}', which 'fmt' "
		"can rewrite; put them in a Sequential, or give them paths= that don't overlap"
	]


APART: dict[str, TaskNode] = {
	"sequential": Sequential(FMT, LINT),
	"no-fixer": Parallel(LINT, LINT),
	"other-type": Parallel(FMT, other(paths=by_suffix((".json",)))),
	"no-paths-token": Parallel(FMT, Task("lint .")),
	"adds-an-option": Parallel(FMT, other(paths=with_an_option)),
	"scope-that-raises": Parallel(FMT, other(paths=only_in_web)),
	"absolute-cwd": Parallel(FMT, other(cwd=Path.cwd())),
	"scope-outside-the-cwd": Parallel(FMT, other(cwd="web", when="api", paths="api")),
	"cells-of-a-matrix": Parallel(FMT, matrix={"PY": ("3.13", "3.14")}),
	"folder-from-an-axis-to-fill": Parallel(FMT, other(paths="{D}"), matrix={"D": ()}),
	"nested-projects": Parallel(in_project("api", FMT), in_project("web", LINT)),
}


@pytest.mark.parametrize("node", APART.values(), ids=APART)
def test_no_overlap(node: TaskNode, tmp_path: Path) -> None:
	write_files(tmp_path, "api/a.py", "web/app/c.py", "web/d.json")
	assert overlaps(node, tmp_path) == []


def test_a_pair_of_fixers_is_named_once(tmp_path: Path) -> None:
	write_files(tmp_path, "a.py")
	sort = Task("sort {paths}", name="sort", mutates=True, paths=PYTHON)
	(warning,) = overlaps(Sequential(Parallel(FMT, sort), Parallel(sort, FMT)), tmp_path)
	assert warning.startswith("tasks 'fmt' and 'sort'")


def test_files_are_listed_only_for_a_fixer_beside_another_task(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	monkeypatch.setattr("camas.core.mutation_warnings.files_in", None)
	assert overlaps(Sequential(FMT, Parallel(LINT, LINT)), tmp_path) == []
	with pytest.raises(TypeError):
		overlaps(Parallel(FMT, LINT), tmp_path)


def test_files_that_git_ignores_do_not_overlap(tmp_path: Path) -> None:
	write_files(tmp_path, "build/a.py", "b.txt")
	assert len(overlaps(Parallel(FMT, LINT), tmp_path)) == 1
	(tmp_path / ".gitignore").write_text("build\n", encoding="utf-8")
	track_files(tmp_path, "b.txt")
	assert overlaps(Parallel(FMT, LINT), tmp_path) == []


BARE = Task("t {paths}", name="t", mutates=True)
FIXERS: dict[str, tuple[TaskNode, bool]] = {
	"default": (BARE, True),
	"absolute-cwd": (Task("t {paths}", name="t", mutates=True, cwd=Path.cwd()), True),
	"nested-project": (in_project("web", Task("t {paths}", mutates=True, paths=".")), True),
	"cwd-in-a-nested-project": (
		in_project("web", Task("t {paths}", mutates=True, cwd="app", paths=".")),
		True,
	),
	"scope-from-an-axis": (
		Parallel(
			Task("t {paths}", name="t", mutates=True, paths="{D}"), matrix={"D": ("src", ".")}
		),
		True,
	),
	"axis-to-fill": (Parallel(BARE, matrix={"V": ()}), True),
	"folder": (Sequential(BARE, paths="src"), False),
	"cwd-out-of-the-folder": (Sequential(BARE, paths="src", cwd="src/../tests"), False),
	"cwd-below-its-paths": (Sequential(BARE, paths="web", cwd="web/deep"), False),
	"cwd-from-the-project": (Sequential(BARE, paths="web", cwd="web"), True),
	"any-file-declared": (Sequential(BARE, paths=by_glob(("**/*",))), False),
	"check": (Task("t {paths}", paths="."), False),
	"no-paths-token": (Task("t .", mutates=True, paths="."), False),
}


@pytest.mark.parametrize(("node", "warned"), FIXERS.values(), ids=FIXERS)
def test_warns_about_a_fixer_that_takes_any_file(node: TaskNode, warned: bool) -> None:
	warnings = mutation_warnings((node, node), None)
	assert len(warnings) == warned
	assert all("so a scoped run can hand it files of any type" in w for w in warnings)
