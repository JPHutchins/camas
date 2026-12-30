# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

from pathlib import PurePosixPath
from typing import TYPE_CHECKING

import pytest

from camas import Claude, Command, Config, Parallel, Pipe, Sequential, Task, by_suffix
from camas.core.timings import CacheKey, TaskTiming
from camas.main.compose.names import config_names
from camas.main.compose.rebase import rebase_tree
from camas.main.expression import parse_expression, to_expression
from camas.main.state import ConfigNames
from camas.mcp.catalog import to_list_response

if TYPE_CHECKING:
	from camas.mcp import wire
	from camas.v0.task import TaskNode


def _listed(tasks: dict[str, TaskNode], config: Config) -> wire.ListResponse:
	return to_list_response(
		tasks, config_names({**tasks, "_": config}, tasks, lambda _: ConfigNames())
	)


def test_catalog_lists_sorted_with_markers() -> None:
	lint = Task("ruff check .", name="lint", help="Lint sources")
	test = Task("pytest", name="test")
	ci = Sequential(lint, test, name="ci")
	resp = _listed(
		{"ci": ci, "lint": lint, "test": test}, Config(default_task=ci, github_task=lint)
	)
	assert [t.name for t in resp.tasks] == ["ci", "lint", "test"]
	assert (resp.default, resp.github_default) == ("ci", "lint")
	by_name = {t.name: t for t in resp.tasks}
	assert by_name["ci"].is_default is True
	assert by_name["lint"].is_github_default is True
	assert by_name["lint"].help == "Lint sources"
	assert by_name["test"].help is None


def test_command_preview_is_fully_typed_expression() -> None:
	d = Task("d's actual command", name="d")
	e = Task("e's actual command", name="e")
	a = Parallel(d, e, name="a")
	resp = to_list_response({"ci": Sequential(a, Parallel(Task("b"), Task("c")), name="ci")})
	assert (
		resp.tasks[0].command_preview
		== 'Sequential(Parallel(Task("d\'s actual command", name="d"), Task("e\'s actual command", name="e"), name="a"), Parallel(Task("b"), Task("c")), name="ci")'
	)


def _previews(tasks: dict[str, TaskNode], *, expand: bool = False) -> dict[str, str]:
	return {t.name: t.command_preview for t in to_list_response(tasks, expand=expand).tasks}


def test_a_nested_task_with_its_own_entry_is_shown_by_name() -> None:
	lint = Task("ruff check .", name="lint")
	check = Parallel(lint, Task("pytest"), name="check")
	everything = Sequential(Parallel(lint, "sync"), check, name="all")
	assert _previews({"lint": lint, "check": check, "all": everything}) == {
		"lint": 'Task("ruff check .", name="lint")',
		"check": 'Parallel(lint, Task("pytest"), name="check")',
		"all": 'Sequential(Parallel(lint, Task("sync")), check, name="all")',
	}


def test_a_nested_projects_groups_show_their_tasks_by_name() -> None:
	lint, test = Task("lint .", name="lint"), Task("test .", name="test")
	rust = Task("cargo test", name="rust", cwd="rust")
	fast = Parallel(lint, test, name="fast")
	nodes: tuple[TaskNode, ...] = (lint, test, rust, fast, Sequential(fast, rust, name="check"))
	web = (rebase_tree(node, PurePosixPath("web"), "web", is_root=True) for node in nodes)
	assert _previews({str(node.name): node for node in web}) == {
		"web.lint": 'Task("lint .", name="web.lint", cwd="web")',
		"web.test": 'Task("test .", name="web.test", cwd="web")',
		"web.rust": 'Task("cargo test", name="web.rust", cwd="web/rust")',
		"web.fast": 'Parallel(web.lint, web.test, name="web.fast", cwd="web")',
		"web.check": 'Sequential(web.fast, web.rust, name="web.check", cwd="web")',
	}


@pytest.mark.parametrize("folders", [("web",), ("web", "apps")], ids=["nested", "nested twice"])
def test_a_nested_projects_tasks_with_functions_show_by_name(folders: tuple[str, ...]) -> None:
	lint = Task("lint {paths}", name="lint", paths=by_suffix((".py",)))
	test = Task("test", name="test", when=lambda changed: "a.py" in changed)
	nodes: tuple[TaskNode, ...] = (lint, test, Parallel(lint, test, name="check"))
	for folder in folders:
		nodes = tuple(
			rebase_tree(node, PurePosixPath(folder), folder, is_root=True) for node in nodes
		)
	above = ".".join(reversed(folders))
	shown = _previews({str(node.name): node for node in nodes})[f"{above}.check"]
	assert shown.startswith(f"Parallel({above}.lint, {above}.test, ")


@pytest.mark.parametrize(
	"entries",
	[
		{},
		{"lint": Task("ruff check src", name="lint")},
		{"lint": Task("ruff check .", name="lint", cwd="sub")},
		{"checks": Task("ruff check .", name="lint")},
	],
	ids=["no entry", "another command", "another folder", "another name"],
)
def test_a_nested_task_that_no_entry_of_its_name_equals_is_spelled_out(
	entries: dict[str, TaskNode],
) -> None:
	node = Parallel(Task("ruff check .", name="lint"), name="check")
	assert _previews({**entries, "check": node})["check"] == to_expression(node)


def test_a_preview_by_name_reads_back_as_the_task() -> None:
	tasks: dict[str, TaskNode] = {
		"my-task": Task("a", name="my-task"),
		"libs.b": Task("b", name="libs.b"),
		"\ufb01x": Task("c", name="\ufb01x"),
	}
	node = Sequential(*tasks.values(), name="all")
	shown = _previews({**tasks, "all": node})["all"]
	assert shown == 'Sequential(Ref("my-task"), libs.b, Ref("\ufb01x"), name="all")'
	assert parse_expression(shown, tasks) == node


def test_expand_spells_nested_tasks_out() -> None:
	lint = Task("ruff check .", name="lint")
	check = Parallel(lint, name="check")
	assert _previews({"lint": lint, "check": check}, expand=True)["check"] == to_expression(check)


@pytest.mark.parametrize(
	("expand", "expected"),
	[
		(False, 'Sequential(build, Task("upload", env={\'KEY\': ...}), name="ship")'),
		(
			True,
			'Sequential(Task("make", name="build"), '
			"Task(\"upload\", env={'KEY': 'x'}), name=\"ship\")",
		),
	],
)
def test_a_command_shows_its_nested_tasks_as_a_task_does(expand: bool, expected: str) -> None:
	build = Task("make", name="build")
	resp = to_list_response(
		{"build": build},
		commands={"ship": Command(build, Task("upload", env={"KEY": "x"}), name="ship")},
		expand=expand,
	)
	assert resp.commands[0].command_preview == expected


@pytest.mark.parametrize(
	("command", "expected"),
	[
		(
			Command(Command(Task("upload"), cwd="web", env={"A": "1"}), Task("b"), name="ship"),
			'Sequential(Task("upload", env={\'A\': ...}, cwd="web"), Task("b"), name="ship")',
		),
		(
			Command(Command("a", "b", cwd="web"), "c"),
			'Sequential(Sequential(Task("a"), Task("b"), cwd="web"), Task("c"))',
		),
		(
			Command("probe-rs run", cwd="fw", env={"TOKEN": "hunter2"}),
			'Task("probe-rs run", env={\'TOKEN\': ...}, cwd="fw")',
		),
		(
			Command(Task("make", name="build"), "upload", cwd="fw"),
			'Sequential(build, Task("upload"), cwd="fw")',
		),
	],
	ids=["one task", "a group", "its own", "a task with an entry"],
)
def test_a_command_shows_where_its_steps_run(command: Command, expected: str) -> None:
	tasks: dict[str, TaskNode] = {"build": Task("make", name="build")}
	(shown,) = to_list_response(tasks, commands={"ship": command}).commands
	assert shown.command_preview == expected


@pytest.mark.parametrize("node_type", [Parallel, Sequential, Pipe])
def test_only_expand_shows_the_values_of_env(
	node_type: type[Parallel | Pipe | Sequential],
) -> None:
	leaf = Task("deploy", env={"TOKEN": "hunter2"})
	tasks: dict[str, TaskNode] = {"t": node_type(leaf, env={"STAGE": "production"}, name="t")}
	shown = _previews(tasks)["t"]
	assert "env={'TOKEN': ...}" in shown
	assert "env={'STAGE': ...}" in shown
	assert "hunter2" not in shown
	assert "production" not in shown
	assert "hunter2" in _previews(tasks, expand=True)["t"]
	assert "production" in _previews(tasks, expand=True)["t"]


def test_a_preview_without_env_values_does_not_run() -> None:
	shown = _previews({"t": Task("deploy", env={"TOKEN": "hunter2"}, name="t")})["t"]
	with pytest.raises(SystemExit):
		parse_expression(shown)


def test_no_config_marks_nothing() -> None:
	resp = to_list_response({"t": Task("echo hi", name="t")})
	assert (resp.default, resp.github_default) == (None, None)
	assert resp.tasks[0].is_default is False
	assert resp.tasks[0].is_github_default is False


def test_config_without_defaults_yields_no_markers() -> None:
	resp = _listed({"t": Task("echo hi", name="t")}, Config())
	assert (resp.default, resp.github_default, resp.run_default) == (None, None, None)


def test_run_default_reported_for_agent_only_config() -> None:
	rundef = Task("pytest", name="rundef")
	resp = _listed({"rundef": rundef}, Config(agent=Claude(fix=Task("ruff --fix"), default=rundef)))
	assert (resp.default, resp.run_default) == (None, "rundef")


def test_run_default_prefers_github_task_over_default_task() -> None:
	ci = Task("pytest", name="ci")
	lint = Task("ruff check .", name="lint")
	resp = _listed({"ci": ci, "lint": lint}, Config(default_task=ci, github_task=lint))
	assert (resp.default, resp.run_default) == ("ci", "lint")


def test_matrix_axes_reported_with_unexpanded_preview_by_default() -> None:
	node = Parallel(Task("test {PY}"), matrix={"PY": ("3.13", "3.14")}, name="m")
	resp = to_list_response({"m": node})
	assert resp.tasks[0].matrix_axes == {"PY": ["3.13", "3.14"]}
	assert resp.tasks[0].command_preview == (
		"Parallel(Task(\"test {PY}\"), name=\"m\", matrix={'PY': ('3.13', '3.14')})"
	)


def test_expand_inlines_every_matrix_leaf() -> None:
	node = Parallel(Task("test {PY}"), matrix={"PY": ("3.13", "3.14")}, name="m")
	resp = to_list_response({"m": node}, expand=True)
	assert resp.tasks[0].matrix_axes == {"PY": ["3.13", "3.14"]}
	assert resp.tasks[0].command_preview == (
		"Parallel(Task(\"test 3.13\", name=\"test 3.13 [PY=3.13]\", env={'PY': '3.13'}), "
		'Task("test 3.14", name="test 3.14 [PY=3.14]", env={\'PY\': \'3.14\'}), name="m")'
	)


def test_estimates_composed_onto_matching_task() -> None:
	ci = Sequential(Task("ruff", name="fmt"), Task("pytest", name="run"), name="ci")
	cache = {CacheKey("fmt", 0): TaskTiming(0.5, 1), CacheKey("run", 0): TaskTiming(2.0, 3)}
	resp = to_list_response({"ci": ci, "lint": Task("ruff", name="lint")}, timings=cache)
	by_name = {t.name: t for t in resp.tasks}
	assert by_name["ci"].estimated_s == 2.5
	assert by_name["ci"].samples == 1
	assert by_name["ci"].slowest_leaf == "run"
	assert by_name["ci"].slowest_s == 2.0
	assert by_name["lint"].estimated_s is None
