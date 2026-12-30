# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
from mcp import types
from mcp.shared.memory import create_connected_server_and_client_session

from camas import AgentFormat, Config, Parallel, Pipe, Sequential, Task
from camas.core import timings
from camas.core.completion import RunResult, TaskResult
from camas.core.leaf_log import write_logs
from camas.main.check import CheckerErr, CheckerNotFound, CheckerOk
from camas.main.compose.names import config_names
from camas.main.state import ConfigNames, LoadErr, LoadOk
from camas.mcp import run_dirs, serve, wire
from camas.mcp.catalog import to_list_response
from camas.mcp.result import to_plan_response
from camas.mcp.serve import Compat, Session
from camas.v0.completion import Errored, Finished, Skipped, Stopped
from camas.v0.config import Claude

from ..repositories import track_files, write_files

if TYPE_CHECKING:
	from collections.abc import Callable

	from camas.main.check import TypeCheckResult
	from camas.v0.task import TaskNode


def _session(
	tasks: dict[str, TaskNode], config: Config | None, base: Path, *, rich: bool = False
) -> Session:
	state = LoadOk(
		tasks=tasks,
		source=base / "tasks.py",
		scope_effects={},
		config=config,
		config_names=config_names({**tasks, "_": config}, tasks, lambda _: ConfigNames()),
	)
	return Session(state, base, Compat(emit_structured=rich))


def _resolved_session(base: Path, *, rich: bool = False) -> Session:
	"""A session resolved from ``base``'s tasks source, as ``call_handler`` refreshes one before
	dispatching any read-only handler."""
	return Session(serve.resolve_project(base), base, Compat(emit_structured=rich))


PASS = Task(("python", "-c", "print('ok')"), name="lint")
FAIL = Task(("python", "-c", "import sys; print('boom'); sys.exit(3)"), name="bad")


def _leaf_names(result: types.CallToolResult) -> list[str]:
	assert result.structuredContent is not None
	return [leaf["name"] for leaf in result.structuredContent["leaves"]]


def _task_enum(input_schema: dict[str, Any]) -> list[str]:
	"""The task-name enum, spliced onto the string branch of the optional ``task`` field."""
	branches = input_schema["properties"]["task"]["anyOf"]
	enum: list[str] = next(b["enum"] for b in branches if b.get("type") == "string")
	return enum


def test_resolve_project_finds_tasks_py(tmp_path: Path) -> None:
	(tmp_path / "tasks.py").write_text("from camas import Task\nlint = Task('ruff check .')\n")
	state = serve.resolve_project(tmp_path)
	assert isinstance(state, LoadOk)
	assert "lint" in state.tasks


def test_resolve_project_broken_tasks_py_is_load_err(tmp_path: Path) -> None:
	(tmp_path / "tasks.py").write_text("raise RuntimeError('boom')\n")
	assert isinstance(serve.resolve_project(tmp_path), LoadErr)


def test_resolve_project_finds_pyproject(tmp_path: Path) -> None:
	(tmp_path / "pyproject.toml").write_text('[tool.camas.tasks]\nlint = "ruff check ."\n')
	state = serve.resolve_project(tmp_path)
	assert isinstance(state, LoadOk)
	assert "lint" in state.tasks


def test_resolve_project_bad_pyproject_is_load_err(tmp_path: Path) -> None:
	(tmp_path / "pyproject.toml").write_text("[tool.camas.tasks]\nlint = 123\n")
	assert isinstance(serve.resolve_project(tmp_path), LoadErr)


def test_resolve_project_walks_past_pyproject_without_tasks(tmp_path: Path) -> None:
	(tmp_path / "tasks.py").write_text("from camas import Task\ntop = Task('echo top')\n")
	sub = tmp_path / "sub"
	sub.mkdir()
	(sub / "pyproject.toml").write_text("[tool.other]\nx = 1\n")
	state = serve.resolve_project(sub)
	assert isinstance(state, LoadOk)
	assert "top" in state.tasks


def test_resolve_project_nothing_found_is_empty(tmp_path: Path) -> None:
	assert serve.task_names(serve.resolve_project(tmp_path)) == ()


def test_resolve_project_quiet_redirects_tasks_py_stdout(
	tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
	(tmp_path / "tasks.py").write_text(
		"print('BANNER')\nfrom camas import Task\nlint = Task('x')\n"
	)
	state = serve.resolve_project_quiet(tmp_path)
	assert isinstance(state, LoadOk)
	assert "lint" in state.tasks
	captured = capsys.readouterr()
	assert "BANNER" not in captured.out
	assert "BANNER" in captured.err


def test_task_names_empty_on_load_error(tmp_path: Path) -> None:
	assert serve.task_names(LoadErr(source=tmp_path / "tasks.py", exception=RuntimeError())) == ()


def test_tools_default_omits_rich_fields() -> None:
	(
		tool_list,
		tool_run,
		tool_check,
		tool_docs,
		tool_gate,
		tool_fix,
		tool_init,
		tool_gh_matrix,
		_,
	) = serve.tools(("a", "b"), Compat(emit_structured=False))
	assert (tool_list.title, tool_list.outputSchema, tool_list.annotations) == (None, None, None)
	assert _task_enum(tool_run.inputSchema) == ["a", "b"]
	assert (tool_run.outputSchema, tool_run.annotations) == (None, None)
	assert (tool_check.title, tool_check.outputSchema, tool_check.annotations) == (None, None, None)
	assert (tool_docs.title, tool_docs.outputSchema, tool_docs.annotations) == (None, None, None)
	assert list(tool_check.inputSchema["properties"]) == ["root"]
	assert tool_docs.inputSchema == serve.NO_ARGS_SCHEMA
	assert tool_list.inputSchema["properties"]["expand_matrix"]["type"] == "boolean"
	assert tool_list.inputSchema["additionalProperties"] is False
	assert (tool_gate.title, tool_gate.outputSchema, tool_gate.annotations) == (None, None, None)
	assert _task_enum(tool_gate.inputSchema) == ["a", "b"]
	assert (tool_fix.title, tool_fix.outputSchema, tool_fix.annotations) == (None, None, None)
	assert _task_enum(tool_fix.inputSchema) == ["a", "b"]
	assert (tool_init.title, tool_init.outputSchema, tool_init.annotations) == (None, None, None)
	assert tool_init.inputSchema["properties"]["verbose"]["default"] is True
	assert tool_init.inputSchema["additionalProperties"] is False
	assert (tool_gh_matrix.title, tool_gh_matrix.outputSchema, tool_gh_matrix.annotations) == (
		None,
		None,
		None,
	)
	assert _task_enum(tool_gh_matrix.inputSchema) == ["a", "b"]


def test_tools_rich_includes_title_annotations_and_schema() -> None:
	(
		tool_list,
		tool_run,
		tool_check,
		tool_docs,
		tool_gate,
		tool_fix,
		tool_init,
		tool_gh_matrix,
		_,
	) = serve.tools((), Compat(emit_structured=True))
	assert tool_list.title == "List camas tasks"
	assert tool_list.annotations is not None
	assert tool_list.annotations.readOnlyHint is True
	assert tool_run.annotations is not None
	assert tool_run.annotations.destructiveHint is True
	assert tool_list.outputSchema is not None
	assert tool_run.outputSchema is not None
	assert tool_run.outputSchema["type"] == "object"
	assert tool_check.title == "Check camas tasks"
	assert tool_check.outputSchema is not None
	assert tool_check.annotations is not None
	assert tool_check.annotations.readOnlyHint is True
	assert tool_docs.title == "How to author camas tasks"
	assert tool_docs.outputSchema is not None
	assert tool_docs.annotations is not None
	assert tool_docs.annotations.readOnlyHint is True
	assert tool_gate.title == "SA-delegation gate"
	assert tool_gate.outputSchema is not None
	assert tool_gate.annotations is not None
	assert tool_gate.annotations == tool_fix.annotations
	assert tool_fix.title == "Run deterministic fix"
	assert tool_fix.outputSchema is not None
	assert tool_fix.annotations is not None
	assert tool_fix.annotations.destructiveHint is True
	assert tool_init.title == "Scaffold a starter tasks.py"
	assert tool_init.outputSchema is not None
	assert tool_init.annotations is not None
	assert tool_init.annotations.readOnlyHint is False
	assert tool_gh_matrix.title == "Emit GitHub Actions matrix"
	assert tool_gh_matrix.outputSchema is not None
	assert tool_gh_matrix.annotations is not None
	assert tool_gh_matrix.annotations.readOnlyHint is True


def test_list_tool_description_declares_github_default() -> None:
	(tool_list, *_rest) = serve.tools((), Compat(emit_structured=False))
	assert tool_list.description is not None
	assert "Config(github_task" in tool_list.description
	assert "null" in tool_list.description
	assert "nested project" in tool_list.description
	assert "`warnings` tells when the CI task isn't exactly what CI runs" in " ".join(
		tool_list.description.split()
	)


async def test_list_tool_description_names_the_way_to_every_command_of_a_task(
	tmp_path: Path,
) -> None:
	description = serve.tools((), Compat()).discovery.description
	assert description is not None
	assert "camas_run(task=..., dry_run=true)" in description
	lint = Task("ruff check .", name="lint")
	tasks: dict[str, TaskNode] = {"lint": lint, "check": Parallel(lint, "pytest", name="check")}
	plan = await serve.run_call(
		_session(tasks, None, tmp_path, rich=True), {"task": "check", "dry_run": True}
	)
	assert plan.structuredContent is not None
	assert plan.structuredContent["tree"] == "check ∥\n┃ lint: ruff check .\n┃ pytest"


@pytest.mark.parametrize(
	("tool", "hint"),
	[
		("camas_list", "Run what `commands` lists with camas_command, never camas_run"),
		("camas_list", "a CI step is just `camas`"),
		("camas_list", "Pass expand_matrix=true"),
		("camas_run", "lines after ┃ run in parallel, those after ├─ and └─ in order"),
		("camas_check", "no tasks file, which camas_init scaffolds"),
		("camas_docs", "read its v0/ submodules for exact signatures"),
		("camas_docs", "validate your work with camas_check"),
		(
			"camas_gate",
			"When a check fails, `rerun` has the arguments that gate the same scope again",
		),
		("camas_init", "Then read camas_docs, validate edits with camas_check"),
		("camas_init", "see the tasks with camas_list"),
		("camas_github_matrix", "consume the whole object with fromJSON(...)"),
		("camas_github_matrix", "`camas <task> --github-matrix=<shape>`"),
	],
)
def test_a_hint_that_never_changes_is_in_the_description_of_its_tool(tool: str, hint: str) -> None:
	(described,) = (each for each in serve.tools((), Compat()) if each.name == tool)
	assert hint in " ".join((described.description or "").split())


def test_no_tool_description_ships_indentation() -> None:
	"""No tool description ships a tab or an indented line: mixed indentation silently defeats
	the ``textwrap.dedent`` the descriptions rely on."""
	tools = serve.tools(("a",), Compat(emit_structured=True))
	descriptions = tuple(tool.description or "" for tool in tools)
	assert all("\t" not in description for description in descriptions)
	assert all(
		not line.startswith(" ")
		for description in descriptions
		for line in description.splitlines()
	)


def test_list_call_text_lists_tasks_and_markers(tmp_path: Path) -> None:
	ci = Sequential(PASS, name="ci")
	session = _session(
		{"ci": ci, "lint": PASS}, Config(default_task=ci, github_task=PASS), tmp_path
	)
	result = serve.list_call(session, {})
	assert result.isError is False
	text = _text(result)
	assert "default (developer's task): ci" in text
	assert "github default" in text
	assert "no-task camas_run runs: lint" in text
	assert "lint" in text
	assert "expand_matrix=true" not in text
	assert result.structuredContent is None


def test_list_call_text_omits_run_default_when_it_matches_default(tmp_path: Path) -> None:
	ci = Sequential(PASS, name="ci")
	session = _session({"ci": ci}, Config(default_task=ci), tmp_path)
	result = serve.list_call(session, {})
	assert result.isError is False
	text = _text(result)
	assert "default (developer's task): ci" in text
	assert "no-task camas_run runs" not in text


def test_list_call_load_error(tmp_path: Path) -> None:
	session = Session(LoadErr(tmp_path / "tasks.py", RuntimeError("boom")), tmp_path, Compat())
	result = serve.list_call(session, {})
	assert result.isError is True
	assert "camas --check" in _text(result)


def test_list_call_load_error_skew_prepends_reconnect_and_cli_hint(tmp_path: Path) -> None:
	(tmp_path / "tasks.py").write_text(
		"# /// script\n# dependencies = [\"camas==999.0.0\"]\n# ///\nraise RuntimeError('boom')\n"
	)
	session = Session(serve.resolve_project(tmp_path), tmp_path, Compat())
	result = serve.list_call(session, {})
	assert result.isError is True
	text = _text(result)
	assert "MCP server is running camas" in text
	assert "reconnect the MCP server" in text
	assert "uv run tasks.py" in text
	assert "Tasks unavailable" in text


def test_list_call_structured_when_rich(tmp_path: Path) -> None:
	session = _session({"lint": PASS}, None, tmp_path, rich=True)
	result = serve.list_call(session, {})
	assert result.structuredContent is not None
	assert result.structuredContent["tasks"][0]["name"] == "lint"


_MATRIX = Parallel(Task("test {PY}"), matrix={"PY": ("3.13", "3.14")}, name="m")


def test_list_call_default_collapses_matrix(tmp_path: Path) -> None:
	result = serve.list_call(_session({"m": _MATRIX}, None, tmp_path), {})
	text = _text(result)
	assert "test {PY}" in text
	assert "[PY=3.13]" not in text
	assert "(matrix: PY=3.13/3.14)" in text


def test_list_call_expand_matrix_inlines_leaves(tmp_path: Path) -> None:
	result = serve.list_call(_session({"m": _MATRIX}, None, tmp_path), {"expand_matrix": True})
	text = _text(result)
	assert "[PY=3.13]" in text
	assert "[PY=3.14]" in text
	assert "expand_matrix=true" not in text


def test_list_call_invalid_arguments_is_tool_error(tmp_path: Path) -> None:
	result = serve.list_call(_session({"m": _MATRIX}, None, tmp_path), {"expand_matrix": "nope"})
	assert result.isError is True
	assert "invalid camas_list arguments" in _text(result)


async def test_run_call_pass(tmp_path: Path) -> None:
	session = _session({"lint": PASS}, None, tmp_path)
	result = await serve.run_call(session, {"task": "lint"})
	assert result.isError is False
	assert "PASSED" in _text(result)


async def test_run_call_failure_is_not_a_tool_error(tmp_path: Path) -> None:
	session = _session({"bad": FAIL}, None, tmp_path)
	result = await serve.run_call(session, {"task": "bad"})
	assert result.isError is False
	text = _text(result)
	assert "FAILED" in text
	assert "boom" in text
	links = [c for c in result.content if isinstance(c, types.ResourceLink)]
	assert len(links) == 1
	log = tmp_path / ".camas" / "runs" / "bad" / "1" / "000_bad.log"
	assert log.is_file()
	assert "boom" in log.read_text()


async def test_run_call_nudges_when_failing_leaf_has_no_agent_format(tmp_path: Path) -> None:
	session = _session({"bad": FAIL}, None, tmp_path)
	result = await serve.run_call(session, {"task": "bad"})
	text = _text(result)
	assert "Tip:" in text
	assert "agent_format" in text


async def test_run_call_omits_nudge_when_passing(tmp_path: Path) -> None:
	session = _session({"lint": PASS}, None, tmp_path)
	result = await serve.run_call(session, {"task": "lint"})
	assert "Tip:" not in _text(result)


async def test_run_call_skipped_reports_blocker(tmp_path: Path) -> None:
	session = _session({"ci": Sequential(FAIL, PASS, name="ci")}, None, tmp_path)
	result = await serve.run_call(session, {"task": "ci"})
	text = _text(result)
	assert "SKIP" in text
	assert "blocked by 'bad'" in text


async def test_run_call_unfilled_required_axis_errors(tmp_path: Path) -> None:
	task = Parallel(Task("echo {PY}"), matrix={"PY": ()}, name="build")
	session = _session({"build": task}, None, tmp_path)
	result = await serve.run_call(session, {"task": "build"})
	assert result.isError is True
	text = _text(result)
	assert "matrix axis 'PY' is required but unset" in text
	assert 'matrix_overrides={"PY": ["VALUE"]}' in text


async def test_run_call_required_axis_filled_by_override_runs(tmp_path: Path) -> None:
	task = Parallel(Task(("python", "-c", "print('ok')")), matrix={"PY": ()}, name="build")
	session = _session({"build": task}, None, tmp_path)
	result = await serve.run_call(session, {"task": "build", "matrix_overrides": {"PY": ["3.13"]}})
	assert result.isError is False
	assert "PASSED" in _text(result)


async def test_run_budget_unfilled_required_axis_errors(tmp_path: Path) -> None:
	task = Parallel(Task("echo {PY}"), matrix={"PY": ()}, name="build")
	session = _session({"build": task}, None, tmp_path)
	result = await serve.run_call(session, {"task": "build", "under": 5.0})
	assert result.isError is True
	assert "required but unset" in _text(result)


async def test_run_call_dry_run_executes_nothing(tmp_path: Path) -> None:
	session = _session({"lint": PASS}, None, tmp_path)
	result = await serve.run_call(session, {"task": "lint", "dry_run": True})
	assert result.isError is False
	assert "fully-resolved plan" in _text(result)
	assert result.structuredContent is None
	assert not (tmp_path / ".camas").exists()


async def test_run_call_dry_run_structured_when_rich(tmp_path: Path) -> None:
	session = _session({"lint": PASS}, None, tmp_path, rich=True)
	result = await serve.run_call(session, {"task": "lint", "dry_run": True})
	assert result.structuredContent is not None
	assert result.structuredContent["returncode"] == 0
	assert result.structuredContent["skipped"] == 0
	assert result.structuredContent["planned"] == 1
	assert result.structuredContent["leaves"] == []


@pytest.mark.parametrize("budget", [{}, {"under": 5.0}])
async def test_run_call_dry_run_answers_with_the_tree_and_only_the_names_of_env(
	tmp_path: Path, budget: dict[str, float]
) -> None:
	node = Parallel(
		Task("echo anon", cwd="work", env={"TOKEN": "s3cret"}),
		Sequential("a", Pipe("b", "c"), name="steps"),
		name="grp",
	)
	session = _session({"grp": node}, None, tmp_path, rich=True)
	result = await serve.run_call(session, {"task": "grp", "dry_run": True, **budget})
	resp = wire.RunResponse.model_validate(result.structuredContent)
	assert resp.tree is not None
	assert resp.tree.splitlines() == [
		"grp ∥",
		"┃ echo anon  (cwd: work) TOKEN=...",
		"┃ steps →",
		"┃ ├─ a",
		"┃ └─ b | c",
		"┃   ├─ b",
		"┃   └─ c",
	]
	assert (resp.planned, resp.leaves) == (4, ())
	assert resp.tree in _text(result)
	assert "s3cret" not in _text(result)


async def test_run_call_has_no_tree_when_it_runs(tmp_path: Path) -> None:
	session = _session({"lint": PASS}, None, tmp_path, rich=True)
	result = await serve.run_call(session, {"task": "lint"})
	assert wire.RunResponse.model_validate(result.structuredContent).tree is None


async def test_run_call_dry_run_no_task_previews_default(tmp_path: Path) -> None:
	"""camas_run(dry_run=true) with no task resolves and previews the default task."""
	default_task = Task(("python", "-c", "print('default')"), name="ci")
	config = Config(default_task=default_task)
	session = _session({"ci": default_task}, config, tmp_path)
	result = await serve.run_call(session, {"dry_run": True})
	assert result.isError is False
	assert "fully-resolved plan" in _text(result)


async def test_run_call_dry_run_no_task_no_default_errors(tmp_path: Path) -> None:
	"""camas_run(dry_run=true) with no task and no config default still errors."""
	config = Config()
	session = _session({"ci": PASS}, config, tmp_path)
	result = await serve.run_call(session, {"dry_run": True})
	assert result.isError is True
	assert "has no task to run" in _text(result)


_SCOPED_SRC = Task(("python", "-c", "print('src')", "{paths}"), name="src_lint", paths="src")
_SCOPED_DOCS = Task(("python", "-c", "print('docs')", "{paths}"), name="docs_lint", paths="docs")


async def test_run_call_paths_prunes_leaves_the_scope_misses(tmp_path: Path) -> None:
	write_files(tmp_path, "src/a.py")
	node = Parallel(_SCOPED_SRC, _SCOPED_DOCS, name="all")
	session = _session({"all": node}, None, tmp_path, rich=True)
	result = await serve.run_call(session, {"task": "all", "paths": ["src/a.py"]})
	assert result.isError is False
	assert _leaf_names(result) == ["src_lint"]
	assert result.structuredContent is not None
	assert "src/a.py" in result.structuredContent["leaves"][0]["command"]


async def test_run_call_paths_no_leaf_covered_runs_nothing(tmp_path: Path) -> None:
	write_files(tmp_path, "docs/x.md")
	session = _session({"lint": _SCOPED_SRC}, None, tmp_path)
	result = await serve.run_call(session, {"task": "lint", "paths": ["docs/x.md"]})
	assert result.isError is False
	assert "No task leaf covers docs/x.md" in _text(result)
	assert not (tmp_path / ".camas").exists()


async def test_run_call_paths_all_outside_repo_runs_nothing(tmp_path: Path) -> None:
	node = Task(("python", "-c", "print('x')", "{paths}"), name="lint", paths=".")
	session = _session({"lint": node}, None, tmp_path)
	result = await serve.run_call(session, {"task": "lint", "paths": [__file__]})
	assert result.isError is False
	assert "No task leaf covers" in _text(result)


async def test_run_call_paths_dry_run_previews_scoped(tmp_path: Path) -> None:
	write_files(tmp_path, "src/a.py")
	node = Task(("python", "-c", "print('x')", "{paths}"), name="lint", paths=".")
	session = _session({"lint": node}, None, tmp_path, rich=True)
	result = await serve.run_call(session, {"task": "lint", "paths": ["src/a.py"], "dry_run": True})
	assert result.structuredContent is not None
	assert "src/a.py" in result.structuredContent["tree"]


async def test_run_call_paths_with_under_scopes_then_budgets(tmp_path: Path) -> None:
	write_files(tmp_path, "src/a.py")
	node = Parallel(_SCOPED_SRC, _SCOPED_DOCS, name="all")
	session = _session({"all": node}, None, tmp_path, rich=True)
	result = await serve.run_call(session, {"task": "all", "paths": ["src/a.py"], "under": 5.0})
	assert result.isError is False
	assert _leaf_names(result) == ["src_lint"]


async def test_run_call_paths_with_under_no_leaf_covered_runs_nothing(tmp_path: Path) -> None:
	write_files(tmp_path, "docs/x.md")
	session = _session({"lint": _SCOPED_SRC}, None, tmp_path)
	result = await serve.run_call(session, {"task": "lint", "paths": ["docs/x.md"], "under": 5.0})
	assert result.isError is False
	assert "No task leaf covers docs/x.md" in _text(result)


async def test_run_call_log_path_in_structured_content_when_rich(tmp_path: Path) -> None:
	session = _session({"bad": FAIL}, None, tmp_path, rich=True)
	result = await serve.run_call(session, {"task": "bad"})
	assert result.structuredContent is not None
	assert result.structuredContent["leaves"][0]["log"].endswith("000_bad.log")


async def test_run_call_records_timing(tmp_path: Path) -> None:
	session = _session({"lint": PASS}, None, tmp_path)
	await serve.run_call(session, {"task": "lint"})
	cache = timings.load(session.camas_dir)
	assert cache[timings.CacheKey("lint", 0)].samples == 1
	assert cache[timings.CacheKey("lint", 0)].elapsed_s >= 0.0


async def test_run_call_dry_run_records_no_timing(tmp_path: Path) -> None:
	session = _session({"lint": PASS}, None, tmp_path)
	await serve.run_call(session, {"task": "lint", "dry_run": True})
	assert timings.load(session.camas_dir) == {}


async def test_list_reflects_recorded_timing(tmp_path: Path) -> None:
	session = _session({"lint": PASS}, None, tmp_path)
	await serve.run_call(session, {"task": "lint"})
	assert "n=1" in _text(serve.list_call(session, {}))


async def test_run_call_unknown_task_is_tool_error(tmp_path: Path) -> None:
	session = _session({"lint": PASS}, None, tmp_path)
	result = await serve.run_call(session, {"task": "nope"})
	assert result.isError is True
	assert "no task named 'nope'" in _text(result)


async def test_run_call_validation_error_is_tool_error(tmp_path: Path) -> None:
	session = _session({"lint": PASS}, None, tmp_path)
	result = await serve.run_call(session, {"task": "lint", "jobs": 0})
	assert result.isError is True
	assert "invalid camas_run arguments" in _text(result)


async def test_run_call_load_error(tmp_path: Path) -> None:
	session = Session(LoadErr(tmp_path / "tasks.py", RuntimeError("boom")), tmp_path, Compat())
	result = await serve.run_call(session, {"task": "lint"})
	assert result.isError is True


async def test_run_call_load_error_no_pin_omits_reconnect_hint(tmp_path: Path) -> None:
	(tmp_path / "tasks.py").write_text("raise RuntimeError('boom')\n")
	session = Session(serve.resolve_project(tmp_path), tmp_path, Compat())
	result = await serve.run_call(session, {"task": "lint"})
	assert result.isError is True
	text = _text(result)
	assert "reconnect the MCP server" not in text
	assert "Tasks unavailable" in text


async def test_run_call_structured_when_rich(tmp_path: Path) -> None:
	session = _session({"lint": PASS}, None, tmp_path, rich=True)
	result = await serve.run_call(session, {"task": "lint"})
	assert result.structuredContent is not None
	assert result.structuredContent["returncode"] == 0


async def test_run_call_unknown_matrix_axis_is_tool_error(tmp_path: Path) -> None:
	node = Parallel(Task("test {PY}"), matrix={"PY": ("3.13",)}, name="m")
	session = _session({"m": node}, None, tmp_path)
	result = await serve.run_call(session, {"task": "m", "matrix_overrides": {"NOPE": ["x"]}})
	assert result.isError is True
	assert "unknown matrix axis" in _text(result)
	assert "NOPE" in _text(result)


async def test_run_call_concurrent_runs_use_distinct_log_dirs(tmp_path: Path) -> None:
	session = _session({"bad": FAIL}, None, tmp_path)
	r1, r2 = await asyncio.gather(
		serve.run_call(session, {"task": "bad"}),
		serve.run_call(session, {"task": "bad"}),
	)
	run_dirs = sorted(p.name for p in (tmp_path / ".camas" / "runs" / "bad").iterdir())
	assert run_dirs == ["1", "2"]
	uris = {str(c.uri) for r in (r1, r2) for c in r.content if isinstance(c, types.ResourceLink)}
	assert len(uris) == 2


def test_server_reports_camas_version(tmp_path: Path) -> None:
	from importlib.metadata import version

	session = _session({"lint": PASS}, None, tmp_path)
	opts = serve.build_server(session).create_initialization_options()
	assert opts.server_version == version("camas")


def test_server_advertises_instructions(tmp_path: Path) -> None:
	server = serve.build_server(_session({"lint": PASS}, None, tmp_path))
	opts = server.create_initialization_options()
	assert opts.instructions is not None
	assert "camas_run" in opts.instructions


_VALID_TASKS = "from camas import Task\nlint = Task('ruff check .')\n"


def _fixed_checker(result: TypeCheckResult) -> Callable[[Path], TypeCheckResult]:
	def checker(_source: Path) -> TypeCheckResult:
		return result

	return checker


def test_check_call_ok_typechecked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
	(tmp_path / "tasks.py").write_text(_VALID_TASKS)
	monkeypatch.setattr("camas.mcp.result.run_typecheck", _fixed_checker(CheckerOk("ty")))
	result = serve.check_call(_resolved_session(tmp_path))
	assert result.isError is False
	assert "OK" in _text(result)
	assert "type-checked clean with ty" in _text(result)


def test_check_call_type_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
	(tmp_path / "tasks.py").write_text(_VALID_TASKS)
	monkeypatch.setattr(
		"camas.mcp.result.run_typecheck", _fixed_checker(CheckerErr("mypy", "error: bad type"))
	)
	result = serve.check_call(_resolved_session(tmp_path))
	assert result.isError is False
	text = _text(result)
	assert "TYPE ERRORS" in text
	assert "error: bad type" in text


def test_check_call_no_checker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
	(tmp_path / "tasks.py").write_text(_VALID_TASKS)
	monkeypatch.setattr("camas.mcp.result.run_typecheck", _fixed_checker(CheckerNotFound()))
	assert "no type checker is available" in _text(serve.check_call(_resolved_session(tmp_path)))


def test_check_call_load_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
	(tmp_path / "tasks.py").write_text("raise RuntimeError('boom in tasks')\n")
	monkeypatch.setattr("camas.mcp.result.run_typecheck", _fixed_checker(CheckerNotFound()))
	result = serve.check_call(_resolved_session(tmp_path))
	assert result.isError is False
	text = _text(result)
	assert "LOAD ERROR" in text
	assert "boom in tasks" in text


def test_check_call_load_error_pyproject(tmp_path: Path) -> None:
	(tmp_path / "pyproject.toml").write_text("[tool.camas.tasks]\nlint = 123\n")
	text = _text(serve.check_call(_resolved_session(tmp_path)))
	assert "LOAD ERROR" in text
	assert "pyproject.toml" in text


def test_check_call_no_tasks(tmp_path: Path) -> None:
	result = serve.check_call(_resolved_session(tmp_path))
	assert result.isError is False
	assert "no tasks.py" in _text(result)


def test_check_call_pyproject_ok_skips_typecheck(tmp_path: Path) -> None:
	(tmp_path / "pyproject.toml").write_text('[tool.camas.tasks]\nlint = "ruff check ."\n')
	result = serve.check_call(_resolved_session(tmp_path))
	assert result.isError is False
	text = _text(result)
	assert "OK" in text
	assert "no type checker ran" in text


async def test_check_via_client_reflects_fresh_disk_state(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	monkeypatch.setattr("camas.mcp.result.run_typecheck", _fixed_checker(CheckerOk("ty")))
	tasks_py = tmp_path / "tasks.py"
	tasks_py.write_text("from camas import Task\na = Task('echo a')\n")
	session = Session(serve.resolve_project(tmp_path), tmp_path, Compat())
	async with create_connected_server_and_client_session(serve.build_server(session)) as client:
		tasks_py.write_text("from camas import Task\na = Task('echo a')\nb = Task('echo b')\n")
		result = await client.call_tool("camas_check", {})
		assert result.isError is False
		assert "2 task(s)" in _text(result)


def test_check_call_structured_when_rich(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
	(tmp_path / "tasks.py").write_text(_VALID_TASKS)
	monkeypatch.setattr("camas.mcp.result.run_typecheck", _fixed_checker(CheckerOk("ty")))
	result = serve.check_call(_resolved_session(tmp_path, rich=True))
	assert result.structuredContent is not None
	assert result.structuredContent["status"] == "ok"
	assert result.structuredContent["checker"] == "ty"


def test_check_call_reports_server_version(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
	from importlib.metadata import version

	(tmp_path / "tasks.py").write_text(_VALID_TASKS)
	monkeypatch.setattr("camas.mcp.result.run_typecheck", _fixed_checker(CheckerOk("ty")))
	result = serve.check_call(_resolved_session(tmp_path, rich=True))
	assert result.structuredContent is not None
	assert result.structuredContent["server_version"] == version("camas")
	assert f"camas server version: {version('camas')}" in _text(result)


def test_check_call_server_version_degrades_when_missing(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	from importlib.metadata import PackageNotFoundError

	def _raise(name: str) -> str:
		raise PackageNotFoundError(name)

	(tmp_path / "tasks.py").write_text(_VALID_TASKS)
	monkeypatch.setattr("camas.mcp.result.run_typecheck", _fixed_checker(CheckerOk("ty")))
	monkeypatch.setattr("camas.mcp.versions.version", _raise)
	result = serve.check_call(_resolved_session(tmp_path, rich=True))
	assert result.structuredContent is not None
	assert result.structuredContent["server_version"] is None
	assert "camas server version" not in _text(result)


def test_check_call_reports_scope_warnings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
	(tmp_path / "tasks.py").write_text(
		"from camas import Config, Task\ncargo = Task('cargo build', paths='.')\n"
		"_ = Config(default_task=Task('fmt {paths}', mutates=True))\n"
	)
	monkeypatch.setattr("camas.mcp.result.run_typecheck", _fixed_checker(CheckerOk("ty")))
	result = serve.check_call(_resolved_session(tmp_path, rich=True))
	assert result.isError is False
	text = _text(result)
	assert "camas_check: OK" in text
	assert "Warnings (advisory — not failures):" in text
	assert "cargo" in text
	assert result.structuredContent is not None
	assert result.structuredContent["status"] == "ok"
	assert [w.split("'")[1] for w in result.structuredContent["warnings"]] == [
		"cargo",
		"fmt {paths}",
	]


def test_check_text_renders_warnings_block_and_keeps_ok_status() -> None:
	resp = wire.CheckResponse(
		status="ok",
		source="/x/tasks.py",
		task_count=1,
		checker="ty",
		warnings=("task 'cargo' sets paths= but its command has no {paths} token",),
	)
	text = serve.check_text(resp)
	assert resp.status == "ok"
	assert "camas_check: OK" in text
	assert "Warnings (advisory — not failures):" in text
	assert "  - task 'cargo' sets paths=" in text


def test_check_text_omits_warnings_block_when_clean() -> None:
	resp = wire.CheckResponse(status="ok", source="/x/tasks.py", task_count=1, checker="ty")
	assert "Warnings" not in serve.check_text(resp)


def test_check_text_omits_server_version_when_none() -> None:
	resp = wire.CheckResponse(
		status="ok", source="/x/tasks.py", task_count=1, checker="ty", server_version=None
	)
	assert "camas server version" not in serve.check_text(resp)


def test_docs_call_serves_tutorial_and_source(tmp_path: Path) -> None:
	result = serve.docs_call(_session({}, None, tmp_path))
	assert result.isError is False
	text = _text(result)
	assert "authoring guide" in text
	assert "source of truth" in text
	assert ": ## Getting started" in text
	assert result.structuredContent is None


def test_docs_call_structured_when_rich(tmp_path: Path) -> None:
	result = serve.docs_call(_session({}, None, tmp_path, rich=True))
	assert result.structuredContent is not None
	assert result.structuredContent["source"].endswith("camas")
	assert "Sequential" in result.structuredContent["tutorial"]


async def test_call_routes_docs(tmp_path: Path) -> None:
	result = await serve.call(_session({}, None, tmp_path), "camas_docs", {})
	assert "authoring guide" in _text(result)


def test_build_server_declares_list_changed(tmp_path: Path) -> None:
	from mcp.server.lowlevel.server import NotificationOptions

	server = serve.build_server(_session({"lint": PASS}, None, tmp_path))
	opts = server.create_initialization_options(NotificationOptions(tools_changed=True))
	assert opts.capabilities.tools is not None
	assert opts.capabilities.tools.listChanged is True


async def test_check_via_client_refreshes_catalog_and_notifies(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	monkeypatch.setattr("camas.mcp.result.run_typecheck", _fixed_checker(CheckerOk("ty")))
	(tmp_path / "tasks.py").write_text(
		"from camas import Task\na = Task(('python', '-c', 'pass'))\n"
	)
	session = Session(serve.resolve_project(tmp_path), tmp_path, Compat())
	async with create_connected_server_and_client_session(serve.build_server(session)) as client:
		first = await client.list_tools()
		run_first = next(t for t in first.tools if t.name == "camas_run")
		assert _task_enum(run_first.inputSchema) == ["a"]
		(tmp_path / "tasks.py").write_text(
			"from camas import Task\n"
			"a = Task(('python', '-c', 'pass'))\n"
			"b = Task(('python', '-c', 'pass'))\n"
		)
		assert "OK" in _text(await client.call_tool("camas_check", {}))
		after = await client.list_tools()
		run_after = next(t for t in after.tools if t.name == "camas_run")
		assert set(_task_enum(run_after.inputSchema)) == {"a", "b"}
		ran = await client.call_tool("camas_run", {"task": "b"})
		assert ran.isError is False
		assert "PASSED" in _text(ran)


def test_resolve_run_node_unknown_task_raises() -> None:
	with pytest.raises(ValueError, match="no task named 'x'"):
		serve.resolve_run_node({"lint": PASS}, wire.RunRequest(task="x"))


def test_resolve_run_node_applies_overrides_but_not_args() -> None:
	"""Passthrough args are the caller's to apply — after keying is derived from the
	pre-passthrough tree — so resolve_run_node hands back the node without them."""
	node = Parallel(Task("test {PY}"), matrix={"PY": ("3.12", "3.13")}, name="m")
	name, resolved = serve.resolve_run_node(
		{"m": node}, wire.RunRequest(task="m", matrix_overrides={"PY": ["3.13"]})
	)
	assert name == "m"
	assert isinstance(resolved, Parallel)
	assert resolved.matrix == {"PY": ("3.13",)}
	leaf_name, leaf = serve.resolve_run_node(
		{"t": Task("pytest", name="t")}, wire.RunRequest(task="t", args=["-v"])
	)
	assert leaf_name == "t"
	assert isinstance(leaf, Task)
	assert leaf.cmd == "pytest"


def test_resolve_run_node_requires_task() -> None:
	with pytest.raises(ValueError, match="has no task to run"):
		serve.resolve_run_node({"lint": PASS}, wire.RunRequest())


def test_resolve_run_node_no_task_keeps_args_for_the_caller() -> None:
	name, leaf = serve.resolve_run_node(
		{}, wire.RunRequest(args=["-v"]), Config(default_task=Task("pytest", name="t"))
	)
	assert name == "t"
	assert isinstance(leaf, Task)
	assert leaf.cmd == "pytest"


def _record(base: Path, leaves: list[tuple[str, float]]) -> None:
	"""Seed whole-tree observations — what an unscoped run would have recorded."""
	camas = base / ".camas"
	camas.mkdir(exist_ok=True)
	timings.record(
		camas, [timings.Observation(timings.CacheKey(label, 0), s, True) for label, s in leaves]
	)


_FMT = Task(("python", "-c", "print('fmt')"), name="fmt", mutates=True)
_LINT = Task(("python", "-c", "print('lint')"), name="lint")
_SLOW = Task(("python", "-c", "print('slow')"), name="slow")


async def test_run_call_under_selects_runs_and_reports(tmp_path: Path) -> None:
	default = Sequential(_FMT, Parallel(_LINT, _SLOW), name="all")
	_record(tmp_path, [("fmt", 0.1), ("lint", 0.2), ("slow", 9.0)])
	session = _session({"all": default}, Config(default_task=default), tmp_path, rich=True)
	result = await serve.run_call(session, {"under": 1.0})
	assert result.isError is False
	text = _text(result)
	assert "Time budget 1.00s — running 2 leaf(s)" in text
	assert "over budget: slow ~9.00s" in text
	assert "PASSED" in text
	assert result.structuredContent is not None
	budget = result.structuredContent["budget"]
	assert set(budget["selected"]) == {"fmt", "lint"}
	assert next(e for e in budget["excluded"] if e["name"] == "slow")["reason"] == "over_budget"


async def test_run_call_under_dry_run_previews(tmp_path: Path) -> None:
	_record(tmp_path, [("a", 0.1)])
	a = Task(("python", "-c", "print('a')"), name="a")
	session = _session({"p": Parallel(a, name="p")}, None, tmp_path, rich=True)
	result = await serve.run_call(session, {"task": "p", "under": 1.0, "dry_run": True})
	assert result.isError is False
	assert "Dry run" in _text(result)
	assert result.structuredContent is not None
	assert result.structuredContent["budget"]["budget_s"] == 1.0


async def test_run_call_under_nothing_fits(tmp_path: Path) -> None:
	_record(tmp_path, [("a", 9.0)])
	a = Task(("python", "-c", "print('a')"), name="a")
	session = _session({"p": Parallel(a, name="p")}, None, tmp_path, rich=True)
	result = await serve.run_call(session, {"task": "p", "under": 0.5})
	assert result.isError is False
	assert result.structuredContent is not None
	(cause,) = result.structuredContent["warnings"]
	assert cause == "All leaves exceed the budget — nothing to run."
	assert _text(result).endswith(cause)


async def test_run_call_under_mid_pipe_cut_says_what_actually_happened(tmp_path: Path) -> None:
	_record(tmp_path, [("gen", 9.0), ("sarif", 0.1)])
	gen = Task("cargo clippy", name="gen")
	sarif = Task("clippy-sarif", name="sarif")
	session = _session({"p": Pipe(gen, sarif, name="p")}, None, tmp_path, rich=True)
	result = await serve.run_call(session, {"task": "p", "under": 1.0})
	assert result.isError is False
	assert result.structuredContent is not None
	(cause,) = result.structuredContent["warnings"]
	assert cause == "A mid-pipe cut would rewire the pipeline — nothing to run."
	assert _text(result).endswith(cause)


async def test_run_call_under_budget_drops_the_last_runnable_leaf(tmp_path: Path) -> None:
	write_files(tmp_path, "src/x.rs")
	_record(tmp_path, [("gen", 9.0)])
	gen = Task("cargo clippy", name="gen")
	sarif = Task("clippy-sarif {paths}", name="sarif", paths="docs")
	session = _session({"p": Pipe(gen, sarif, name="p")}, None, tmp_path, rich=True)
	result = await serve.run_call(session, {"task": "p", "under": 1.0, "paths": ["src/x.rs"]})
	assert result.isError is False
	assert result.structuredContent is not None
	(cause,) = result.structuredContent["warnings"]
	assert (
		cause == "The budget dropped the last runnable leaf for the changed paths — nothing to run."
	)
	assert _text(result).endswith(cause)


async def test_run_call_under_paths_covering_nothing_attaches_the_census(tmp_path: Path) -> None:
	"""The coverage-emptied branch reports its census like every other nothing-ran branch."""
	write_files(tmp_path, "docs/x.md")
	_record(tmp_path, [("check", 0.1)])
	check = Task("check {paths}", name="check", paths="src")
	session = _session({"p": Parallel(check, name="p")}, None, tmp_path, rich=True)
	result = await serve.run_call(session, {"task": "p", "under": 1.0, "paths": ["docs/x.md"]})
	assert result.isError is False
	assert result.structuredContent is not None
	(cause,) = result.structuredContent["warnings"]
	assert cause == "No task leaf covers docs/x.md — nothing to run."
	assert _text(result).endswith(cause)
	budget = result.structuredContent["budget"]
	assert budget["selected"] == []
	assert [leaf["name"] for leaf in budget["not_covered"]] == ["check"]


async def test_run_call_under_reports_untimed(tmp_path: Path) -> None:
	_record(tmp_path, [("a", 0.1)])
	a = Task(("python", "-c", "print('a')"), name="a")
	b = Task(("python", "-c", "print('b')"), name="b")
	session = _session({"p": Parallel(a, b, name="p")}, None, tmp_path, rich=True)
	result = await serve.run_call(session, {"task": "p", "under": 1.0})
	assert "unmeasured (running to record an estimate): b" in _text(result)
	assert result.structuredContent is not None
	assert "b" in result.structuredContent["budget"]["unmeasured"]


def test_budget_report_counts_a_dropped_pipe_honestly() -> None:
	"""A fitting stage of a dropped pipe does not run — the wire report's selected set comes
	from the runnable schedule, not the disposition census."""
	from camas.core.budget import plan_under, summarize
	from camas.core.timings import CacheKey, TaskTiming

	gen = Task("cargo clippy", name="gen")
	sarif = Task("clippy-sarif", name="sarif")
	timings = {
		CacheKey("gen", 0): TaskTiming(9.0, 5),
		CacheKey("sarif", 0): TaskTiming(0.1, 5),
	}
	summary = summarize(plan_under(Pipe(gen, sarif), 1.0, timings))
	report = serve.to_budget_report(summary)
	assert report.selected == ()
	assert {e.name for e in report.excluded} == {"gen"}
	assert {(e.name, e.reason) for e in report.dropped_by_pipe_cut} == {("sarif", "pipe_cut")}
	headline = serve.headline(summary)
	assert "running 0 leaf(s) (0 unmeasured), excluded 1 over budget" in headline
	assert "dropped by pipe cut: sarif ~0.10s" in headline


def test_budget_report_counts_an_untimed_whole_pipe_honestly() -> None:
	"""A pipe kept whole for its untimed sibling runs its over-budget stages too — the wire
	report counts them selected, not excluded."""
	from camas.core.budget import plan_under, summarize
	from camas.core.timings import CacheKey, TaskTiming

	gen = Task("cargo clippy", name="gen")
	sarif = Task("clippy-sarif", name="sarif")
	summary = summarize(plan_under(Pipe(gen, sarif), 1.0, {CacheKey("gen", 0): TaskTiming(9.0, 5)}))
	report = serve.to_budget_report(summary)
	assert set(report.selected) == {"gen", "sarif"}
	assert {e.name for e in report.running_over_budget} == {"gen"}
	assert report.excluded == ()
	assert report.dropped_by_pipe_cut == ()
	headline = serve.headline(summary)
	assert "running 2 leaf(s) (1 unmeasured), excluded 0 over budget" in headline
	assert "running anyway to measure untimed pipe siblings: gen ~9.00s" in headline


async def test_run_call_under_no_task_no_default_errors(tmp_path: Path) -> None:
	session = _session({"lint": PASS}, None, tmp_path)
	result = await serve.run_call(session, {"under": 1.0})
	assert result.isError is True
	assert "has no task to run" in _text(result)


async def test_run_call_under_no_task_config_present_no_default_errors(tmp_path: Path) -> None:
	session = _session({"lint": PASS}, Config(), tmp_path)
	result = await serve.run_call(session, {"under": 1.0})
	assert result.isError is True
	assert "has no task to run" in _text(result)


async def test_run_call_under_no_task_labels_by_default_name(tmp_path: Path) -> None:
	default = Sequential(_FMT, Parallel(_LINT, _SLOW), name="ci")
	_record(tmp_path, [("fmt", 0.1), ("lint", 0.2), ("slow", 9.0)])
	session = _session({"ci": default}, Config(default_task=default), tmp_path)
	result = await serve.run_call(session, {"under": 5.0})
	assert result.isError is False
	assert "camas_run 'ci'" in _text(result)


async def test_run_call_under_rejects_args(tmp_path: Path) -> None:
	session = _session({"lint": PASS}, Config(default_task=PASS), tmp_path)
	result = await serve.run_call(session, {"under": 1.0, "args": ["-v"]})
	assert result.isError is True
	assert "'args'" in _text(result)


async def test_run_call_missing_task_errors(tmp_path: Path) -> None:
	session = _session({"lint": PASS}, None, tmp_path)
	result = await serve.run_call(session, {})
	assert result.isError is True
	assert "has no task to run" in _text(result)


async def test_run_call_no_task_runs_default(tmp_path: Path) -> None:
	default = Sequential(PASS, name="ci")
	session = _session({"ci": default}, Config(default_task=default), tmp_path)
	result = await serve.run_call(session, {})
	assert result.isError is False
	assert "camas_run 'ci'" in _text(result)
	assert (tmp_path / ".camas" / "runs" / "ci").is_dir()


async def test_run_call_no_task_anonymous_default_labels_default_task(tmp_path: Path) -> None:
	anon = Task(("python", "-c", "print('ok')"))
	session = _session({}, Config(default_task=anon), tmp_path)
	result = await serve.run_call(session, {})
	assert result.isError is False
	assert "camas_run 'default task'" in _text(result)


async def test_run_call_no_task_config_present_no_default_errors(tmp_path: Path) -> None:
	session = _session({"lint": PASS}, Config(), tmp_path)
	result = await serve.run_call(session, {})
	assert result.isError is True
	assert "has no task to run" in _text(result)


async def test_run_call_no_task_applies_matrix_overrides(tmp_path: Path) -> None:
	default = Parallel(Task("echo {PY}", name="t"), matrix={"PY": ("3.12", "3.13")}, name="m")
	session = _session({"m": default}, Config(default_task=default), tmp_path, rich=True)
	result = await serve.run_call(session, {"dry_run": True, "matrix_overrides": {"PY": ["3.13"]}})
	assert result.isError is False
	assert result.structuredContent is not None
	assert result.structuredContent["planned"] == 1
	assert "echo 3.13" in result.structuredContent["tree"]


async def test_run_call_no_task_unknown_axis_errors(tmp_path: Path) -> None:
	default = Parallel(Task("echo {PY}", name="t"), matrix={"PY": ("3.13",)}, name="m")
	session = _session({"m": default}, Config(default_task=default), tmp_path)
	result = await serve.run_call(session, {"matrix_overrides": {"NOPE": ["x"]}})
	assert result.isError is True
	assert "unknown matrix axis" in _text(result)


async def test_run_call_under_unknown_task_errors(tmp_path: Path) -> None:
	session = _session({"lint": PASS}, None, tmp_path)
	result = await serve.run_call(session, {"task": "nope", "under": 1.0})
	assert result.isError is True
	assert "no task named 'nope'" in _text(result)


async def test_run_call_under_applies_matrix_override(tmp_path: Path) -> None:
	node = Parallel(Task("echo {PY}", name="t"), matrix={"PY": ("3.12", "3.13")}, name="m")
	session = _session({"m": node}, None, tmp_path)
	result = await serve.run_call(
		session, {"task": "m", "under": 1.0, "matrix_overrides": {"PY": ["3.13"]}}
	)
	assert result.isError is False
	assert "running 1 leaf(s)" in _text(result)


async def test_run_call_under_bad_matrix_override_errors(tmp_path: Path) -> None:
	node = Parallel(Task("echo {PY}", name="t"), matrix={"PY": ("3.12",)}, name="m")
	session = _session({"m": node}, None, tmp_path)
	result = await serve.run_call(
		session, {"task": "m", "under": 1.0, "matrix_overrides": {"NOPE": ["x"]}}
	)
	assert result.isError is True
	assert "unknown matrix axis" in _text(result)


def test_create_run_log_dir_numbers_each_task_from_the_directories_on_disk(tmp_path: Path) -> None:
	camas_dir = tmp_path / ".camas"
	first = run_dirs.create_run_log_dir(camas_dir, "ci")
	assert (camas_dir / ".gitignore").read_text() == "*\n"
	assert first == camas_dir / "runs" / "ci" / "1"
	second = run_dirs.create_run_log_dir(camas_dir, "ci")
	assert second == camas_dir / "runs" / "ci" / "2"
	assert run_dirs.create_run_log_dir(camas_dir, "lint").name == "1"
	(camas_dir / "runs" / "ci" / "41").mkdir()
	(camas_dir / "runs" / "ci" / "42").write_text("a file holds the next number")
	assert run_dirs.create_run_log_dir(camas_dir, "ci").name == "43"


def _mk_run_dir(task_dir: Path, name: str, *, mtime: float) -> Path:
	d = task_dir / name
	d.mkdir(parents=True)
	os.utime(d, ns=(int(mtime * 1_000_000_000), int(mtime * 1_000_000_000)))
	return d


def test_prune_run_dirs_noop_under_keep_n(tmp_path: Path) -> None:
	"""Fewer run dirs than ``keep_n`` — nothing is pruned."""
	task_dir = tmp_path / "runs" / "ci"
	dirs = [_mk_run_dir(task_dir, str(i), mtime=i) for i in range(1, 4)]
	assert run_dirs.prune_run_dirs(task_dir, dirs[-1], keep_n=10) == ()
	assert all(d.is_dir() for d in dirs)


def test_prune_run_dirs_caps_at_keep_n(tmp_path: Path) -> None:
	task_dir = tmp_path / "runs" / "ci"
	dirs = [_mk_run_dir(task_dir, str(i), mtime=i) for i in range(1, 13)]
	removed = run_dirs.prune_run_dirs(task_dir, dirs[-1], keep_n=10)
	assert {d.name for d in removed} == {"1", "2"}
	assert sorted((d.name for d in task_dir.iterdir()), key=int) == [str(i) for i in range(3, 13)]


def test_prune_run_dirs_keeps_newest_removes_oldest(tmp_path: Path) -> None:
	task_dir = tmp_path / "runs" / "ci"
	oldest = _mk_run_dir(task_dir, "1", mtime=1)
	newest = _mk_run_dir(task_dir, "2", mtime=100)
	removed = run_dirs.prune_run_dirs(task_dir, newest, keep_n=1)
	assert removed == (oldest,)
	assert not oldest.exists()
	assert newest.exists()


def test_prune_run_dirs_always_keeps_the_just_created_dir(tmp_path: Path) -> None:
	"""``keep`` survives even though it is the newest and would already rank first by mtime —
	the guarantee doesn't rely on mtime ordering."""
	task_dir = tmp_path / "runs" / "ci"
	older = [_mk_run_dir(task_dir, str(i), mtime=i) for i in range(1, 11)]
	keep = _mk_run_dir(task_dir, "11", mtime=11)
	removed = run_dirs.prune_run_dirs(task_dir, keep, keep_n=1)
	assert keep.exists()
	assert set(removed) == set(older)


def test_prune_run_dirs_ignores_non_numeric_entries(tmp_path: Path) -> None:
	task_dir = tmp_path / "runs" / "ci"
	oldest = _mk_run_dir(task_dir, "1", mtime=1)
	keep = _mk_run_dir(task_dir, "2", mtime=2)
	stray_file = task_dir / "notes.txt"
	stray_file.write_text("keep me")
	stray_dir = task_dir / "latest"
	stray_dir.mkdir()
	removed = run_dirs.prune_run_dirs(task_dir, keep, keep_n=1)
	assert removed == (oldest,)
	assert stray_file.exists()
	assert stray_dir.exists()


def test_prune_run_dirs_ignores_non_decimal_digit_entries(tmp_path: Path) -> None:
	"""``'²'.isdigit()`` is true but ``int('²')`` raises — such an entry is foreign, not a run."""
	task_dir = tmp_path / "runs" / "ci"
	oldest = _mk_run_dir(task_dir, "1", mtime=1)
	keep = _mk_run_dir(task_dir, "2", mtime=2)
	superscript = _mk_run_dir(task_dir, "²", mtime=3)
	removed = run_dirs.prune_run_dirs(task_dir, keep, keep_n=1)
	assert removed == (oldest,)
	assert superscript.exists()


def test_prune_run_dirs_deletion_is_best_effort(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	"""Deletion never raises — ``shutil.rmtree`` is called with ``ignore_errors=True``."""
	task_dir = tmp_path / "runs" / "ci"
	oldest = _mk_run_dir(task_dir, "1", mtime=1)
	keep = _mk_run_dir(task_dir, "2", mtime=2)
	calls: list[tuple[Path, bool]] = []

	def _fake_rmtree(d: Path, ignore_errors: bool = False) -> None:
		calls.append((d, ignore_errors))

	monkeypatch.setattr("camas.mcp.run_dirs.shutil.rmtree", _fake_rmtree)
	removed = run_dirs.prune_run_dirs(task_dir, keep, keep_n=1)
	assert removed == (oldest,)
	assert calls == [(oldest, True)]
	assert oldest.exists()


def test_create_run_log_dir_prunes_to_run_log_keep(tmp_path: Path) -> None:
	"""A long session accumulating runs beyond ``RUN_LOG_KEEP`` stays capped, newest kept."""
	camas_dir = tmp_path / ".camas"
	total = run_dirs.RUN_LOG_KEEP + 3
	created: list[Path] = []
	for i in range(1, total + 1):
		d = run_dirs.create_run_log_dir(camas_dir, "ci")
		os.utime(d, ns=(i * 1_000_000_000, i * 1_000_000_000))
		created.append(d)
	remaining = sorted(int(p.name) for p in (camas_dir / "runs" / "ci").iterdir())
	assert remaining == list(range(total - run_dirs.RUN_LOG_KEEP + 1, total + 1))
	assert created[-1].exists()


def test_a_run_in_progress_is_not_pruned(tmp_path: Path) -> None:
	with run_dirs.run_dir_for(tmp_path / ".camas", "ci") as slow:
		for _ in range(run_dirs.RUN_LOG_KEEP + 1):
			with run_dirs.run_dir_for(tmp_path / ".camas", "ci"):
				pass
		assert slow.is_dir()
	assert list(slow.iterdir()) == []


def test_a_run_that_died_long_ago_is_pruned(tmp_path: Path) -> None:
	dead = _mk_run_dir(tmp_path, "1", mtime=1)
	(dead / run_dirs.RUNNING_MARKER).touch()
	os.utime(dead / run_dirs.RUNNING_MARKER, (1, 1))
	os.utime(dead, (1, 1))
	keep = _mk_run_dir(tmp_path, "2", mtime=2)
	assert run_dirs.prune_run_dirs(tmp_path, keep, keep_n=1) == (dead,)


def test_a_run_that_does_not_finish_leaves_no_directory(tmp_path: Path) -> None:
	with pytest.raises(KeyboardInterrupt), run_dirs.run_dir_for(tmp_path / ".camas", "ci") as made:
		raise KeyboardInterrupt
	assert not made.exists()


async def test_a_run_that_deletes_the_camas_dir_leaves_it_out_of_git(tmp_path: Path) -> None:
	clean = Task(
		("python", "-c", "import shutil; shutil.rmtree('.camas'); print('gone')"), name="clean"
	)
	await serve.run_call(_session({"clean": clean}, None, tmp_path), {"task": "clean"})
	assert (tmp_path / ".camas" / ".gitignore").read_text() == "*\n"
	assert (tmp_path / ".camas" / "runs" / "clean" / "1" / "000_clean.log").exists()


@pytest.mark.parametrize("tool", ["camas_run", "camas_fix"])
async def test_a_run_goes_on_when_the_camas_dir_cannot_be_made(tmp_path: Path, tool: str) -> None:
	(tmp_path / ".camas").write_text("a file in the way")
	session = _session({"bad": FAIL}, None, tmp_path, rich=True)
	result = await serve.call(session, tool, {"task": "bad"})
	resp = wire.RunResponse.model_validate(result.structuredContent)
	assert resp.failed == 1
	assert resp.leaves[0].log is not None
	assert Path(resp.leaves[0].log).name == "000_bad.log"


def test_write_logs_writes_output_skips_empty_and_skipped(tmp_path: Path) -> None:
	result = RunResult(
		returncode=1,
		results=(
			TaskResult("ok task", Finished(0, 0.1, (b"hello\n",))),
			TaskResult("empty", Finished(0, 0.1, ())),
			TaskResult("stopped", Stopped(130, 0.2, (b"\x1b[31mbye\x1b[0m\n",))),
			TaskResult("skip", Skipped(1, "ok task")),
		),
		elapsed=0.3,
	)
	logs = write_logs(tmp_path, result)
	assert logs[0] is not None
	assert logs[1] is None
	assert logs[2] is not None
	assert logs[3] is None
	assert (tmp_path / "000_ok_task.log").read_text() == "hello\n"
	stopped = (tmp_path / "002_stopped.log").read_text()
	assert "bye" in stopped
	assert "\x1b" not in stopped


def test_write_logs_skips_errored_leaf(tmp_path: Path) -> None:
	result = RunResult(
		returncode=1,
		results=(TaskResult("ghost", Errored(127, "no such file or directory: ghost")),),
		elapsed=0.01,
	)
	logs = write_logs(tmp_path, result)
	assert logs == (None,)


def test_write_logs_makes_a_missing_run_directory(tmp_path: Path) -> None:
	result = RunResult(1, (TaskResult("slow", Finished(1, 9.0, (b"late\n",))),), 9.0)
	(log,) = write_logs(tmp_path / "runs" / "1", result)
	assert log is not None
	assert log.read_text() == "late\n"


def test_write_logs_does_without_a_log_that_cannot_be_written(tmp_path: Path) -> None:
	(tmp_path / "runs").write_text("a file in the way")
	result = RunResult(1, (TaskResult("lint", Finished(1, 0.1, (b"bad\n",))),), 0.1)
	assert write_logs(tmp_path / "runs", result) == (None,)


def _logged_names(result: types.CallToolResult) -> list[str]:
	return [link.name for link in result.content if isinstance(link, types.ResourceLink)]


async def test_a_failed_pipe_links_the_log_that_holds_its_output(tmp_path: Path) -> None:
	tests = Task(
		(
			"python",
			"-c",
			"import sys; print('FAILED test_x'); print('1 failed', file=sys.stderr); sys.exit(1)",
		),
		name="tests",
	)
	tee = Task(("python", "-c", "import sys; print(sys.stdin.read())"), name="tee")
	suite = Parallel(Pipe(tests, tee, name="suite"), PASS)
	session = _session({"all": suite}, None, tmp_path, rich=True)
	result = await serve.run_call(session, {"task": "all"})
	resp = wire.RunResponse.model_validate(result.structuredContent)
	assert _leaf_names(result) == ["tests", "tee", "lint"]
	assert (resp.passed, resp.failed) == (2, 1)
	assert resp.diagnostics is not None
	assert [(e.name, e.payload.strip(), e.log) for e in resp.diagnostics] == [
		("suite", "FAILED test_x", resp.leaves[1].log),
		("tests", "1 failed", resp.leaves[0].log),
	]
	assert _logged_names(result) == ["tests", "tee"]
	assert "suite (exit 1, raw)\n    FAILED test_x" in _text(result)


def test_leaf_lines_covers_errored_status() -> None:
	leaf = wire.LeafReport(
		name="ghost",
		command="does-not-exist",
		completion=wire.Errored(
			returncode=127, message="no such file or directory: does-not-exist"
		),
	)
	lines = serve.leaf_lines(leaf, None)
	assert lines == ("ERROR  ghost (exit 127): no such file or directory: does-not-exist",)


def test_run_text_covers_every_status() -> None:
	resp = wire.RunResponse(
		returncode=1,
		elapsed=1.0,
		passed=1,
		failed=2,
		skipped=2,
		interrupt_count=1,
		leaves=(
			wire.LeafReport(
				name="ok1", command="c", completion=wire.Finished(returncode=0, elapsed=0.1)
			),
			wire.LeafReport(
				name="bad",
				command="c",
				completion=wire.Finished(returncode=2, elapsed=0.2),
			),
			wire.LeafReport(
				name="stp",
				command="c",
				completion=wire.Stopped(returncode=0, elapsed=0.3, output=["bye"]),
			),
			wire.LeafReport(
				name="s1", command="c", completion=wire.Skipped(returncode=2, blocked_by="bad")
			),
			wire.LeafReport(name="s2", command="c", completion=wire.Skipped(returncode=2)),
		),
		diagnostics=(
			wire.AgentEnvelope(
				name="bad", exit_code=2, output_kind="raw", payload="err", truncated=True
			),
		),
	)
	bad_log = Path("/logs/bad.log")
	text = serve.run_text("ci", resp, (None, bad_log, None, None, None))
	assert "FAILED (returncode=1)" in text
	assert "ok     ok1" in text
	assert "FAIL   bad" in text
	assert "Failures:\n  bad (exit 2, raw)\n    err\n    … truncated" in text
	assert f"full log: {bad_log}" in text
	assert "STOP   stp" in text
	assert "    bye" in text
	assert "SKIP   s1 — blocked by 'bad'" in text
	assert "SKIP   s2" in text
	assert "s2 —" not in text


def test_list_text_renders_matrix_and_no_markers() -> None:
	resp = wire.ListResponse(
		tasks=(
			wire.TaskInfo(
				name="m", command_preview="test {PY}", matrix_axes={"PY": ["3.13", "3.14"]}
			),
		),
		default=None,
	)
	text = serve.list_text(resp)
	assert "default" not in text
	assert "(matrix: PY=3.13/3.14)" in text


def test_list_text_shows_help_and_expansion_together() -> None:
	resp = wire.ListResponse(
		tasks=(
			wire.TaskInfo(
				name="lint",
				help="Lint sources",
				command_preview='Task("ruff check .", name="lint")',
			),
		),
		default=None,
	)
	text = serve.list_text(resp)
	assert "Lint sources" in text
	assert 'Task("ruff check .", name="lint")' in text


def test_dry_run_text_shows_resolved_commands() -> None:
	text = serve.dry_run_text(to_plan_response(Parallel(Task("a"), Task("b"), name="p")))
	assert "fully-resolved plan" in text
	assert text.endswith("p ∥\n┃ a\n┃ b")


def test_list_text_shows_timing_with_slowest_leaf() -> None:
	resp = wire.ListResponse(
		tasks=(
			wire.TaskInfo(
				name="check",
				command_preview="x",
				estimated_s=32.0,
				samples=2,
				slowest_leaf="test",
				slowest_s=31.9,
			),
		),
		default=None,
	)
	assert "[~32.00s, slowest test 31.90s, n=2]" in serve.list_text(resp)


def test_list_text_omits_slowest_when_it_is_the_task_itself() -> None:
	resp = wire.ListResponse(
		tasks=(
			wire.TaskInfo(
				name="lint",
				command_preview="x",
				estimated_s=0.2,
				samples=1,
				slowest_leaf="lint",
				slowest_s=0.2,
			),
		),
		default=None,
	)
	line = serve.list_text(resp)
	assert "[~0.20s, n=1]" in line
	assert "slowest" not in line


def test_error_result_is_tool_error() -> None:
	err = serve.error_result("nope")
	assert err.isError is True
	assert _text(err) == "nope"


async def test_in_memory_round_trip(tmp_path: Path) -> None:
	(tmp_path / "tasks.py").write_text(
		"from camas import Config, Task\n"
		"lint = Task(('python', '-c', 'pass'))\n"
		"_ = Config(default_task=lint)\n"
	)
	session = Session(serve.resolve_project(tmp_path), tmp_path, Compat())
	async with create_connected_server_and_client_session(serve.build_server(session)) as client:
		listed = await client.list_tools()
		assert {t.name for t in listed.tools} == {
			"camas_list",
			"camas_run",
			"camas_check",
			"camas_docs",
			"camas_gate",
			"camas_fix",
			"camas_init",
			"camas_github_matrix",
			"camas_command",
		}
		catalog = await client.call_tool("camas_list", {})
		assert "lint" in _text(catalog)
		run = await client.call_tool("camas_run", {"task": "lint"})
		assert run.isError is False
		assert "PASSED" in _text(run)
		unknown = await client.call_tool("camas_run", {"task": "lint", "dry_run": True})
		assert "fully-resolved plan" in _text(unknown)


async def test_list_via_client_expands_matrix_on_request(tmp_path: Path) -> None:
	(tmp_path / "tasks.py").write_text(
		"from camas import Parallel, Task\nm = Parallel(Task('test {PY}'), matrix={'PY': ('3.13', '3.14')})\n"
	)
	session = Session(serve.resolve_project(tmp_path), tmp_path, Compat())
	async with create_connected_server_and_client_session(serve.build_server(session)) as client:
		collapsed = _text(await client.call_tool("camas_list", {}))
		assert "[PY=3.13]" not in collapsed
		expanded = _text(await client.call_tool("camas_list", {"expand_matrix": True}))
		assert "[PY=3.13]" in expanded
		assert "[PY=3.14]" in expanded


async def test_call_unknown_tool_is_error(tmp_path: Path) -> None:
	session = _session({"lint": PASS}, None, tmp_path)
	result = await serve.call(session, "camas_nope", {})
	assert result.isError is True
	assert "unknown tool 'camas_nope'" in _text(result)


def test_session_refresh_picks_up_edits(tmp_path: Path) -> None:
	tasks_py = tmp_path / "tasks.py"
	tasks_py.write_text("from camas import Task\na = Task('x')\n")
	session = Session(serve.resolve_project(tmp_path), tmp_path, Compat())
	assert serve.task_names(session.project) == ("a",)
	tasks_py.write_text("from camas import Task\na = Task('x')\nb = Task('y')\n")
	session.refresh()
	assert set(serve.task_names(session.project)) == {"a", "b"}


def test_session_refresh_reresolves_when_file_unchanged(tmp_path: Path) -> None:
	(tmp_path / "tasks.py").write_text("from camas import Task\na = Task('x')\n")
	session = Session(serve.resolve_project(tmp_path), tmp_path, Compat())
	pinned = session.project
	session.refresh()
	assert session.project is not pinned
	assert serve.task_names(session.project) == ("a",)


def test_session_refresh_noop_without_source(tmp_path: Path) -> None:
	session = Session(serve.resolve_project(tmp_path), tmp_path, Compat())
	session.refresh()
	assert serve.task_names(session.project) == ()


def test_session_refresh_on_deleted_source_reresolves(tmp_path: Path) -> None:
	tasks_py = tmp_path / "tasks.py"
	tasks_py.write_text("from camas import Task\na = Task('x')\n")
	session = Session(serve.resolve_project(tmp_path), tmp_path, Compat())
	tasks_py.unlink()
	session.refresh()
	assert serve.task_names(session.project) == ()


def test_session_refresh_handles_load_error_source(tmp_path: Path) -> None:
	(tmp_path / "tasks.py").write_text("raise RuntimeError('boom')\n")
	session = Session(serve.resolve_project(tmp_path), tmp_path, Compat())
	assert isinstance(session.project, LoadErr)
	session.refresh()
	assert isinstance(session.project, LoadErr)


def test_session_refresh_clears_stale_version_warning(tmp_path: Path) -> None:
	(tmp_path / "tasks.py").write_text(_VALID_TASKS)
	session = Session(serve.resolve_project(tmp_path), tmp_path, Compat())
	session.version_warning = "WARNING: stale"
	session.refresh()
	assert session.version_warning is None


async def test_run_via_client_picks_up_new_task_without_check(tmp_path: Path) -> None:
	tasks_py = tmp_path / "tasks.py"
	tasks_py.write_text("from camas import Task\na = Task(('python', '-c', 'pass'))\n")
	session = Session(serve.resolve_project(tmp_path), tmp_path, Compat())
	async with create_connected_server_and_client_session(serve.build_server(session)) as client:
		tasks_py.write_text(
			"from camas import Task\n"
			"a = Task(('python', '-c', 'pass'))\n"
			"b = Task(('python', '-c', 'pass'))\n"
		)
		ran = await client.call_tool("camas_run", {"task": "b"})
		assert ran.isError is False
		assert "PASSED" in _text(ran)


def _glob_check_tasks_py() -> str:
	return (
		"from pathlib import Path\n"
		"from camas import Task\n"
		"_t = [str(p) for p in sorted((Path(__file__).parent / 'targets').glob('*.txt'))]\n"
		"check = Task(('python', '-c', "
		"'import os,sys; sys.exit(0 if all(map(os.path.exists, sys.argv[1:])) else 1)', "
		"*_t), name='check')\n"
	)


def test_session_refresh_reflects_filesystem_derived_command(tmp_path: Path) -> None:
	targets = tmp_path / "targets"
	targets.mkdir()
	(targets / "a.txt").write_text("")
	(tmp_path / "tasks.py").write_text(_glob_check_tasks_py())
	session = Session(serve.resolve_project(tmp_path), tmp_path, Compat())
	assert isinstance(session.project, LoadOk)
	before_task = session.project.tasks["check"]
	assert isinstance(before_task, Task)
	assert isinstance(before_task.cmd, tuple)
	assert before_task.cmd[-1].endswith("a.txt")
	(targets / "a.txt").rename(targets / "b.txt")
	session.refresh()
	assert isinstance(session.project, LoadOk)
	after_task = session.project.tasks["check"]
	assert isinstance(after_task, Task)
	assert isinstance(after_task.cmd, tuple)
	assert after_task.cmd[-1].endswith("b.txt")


async def test_run_via_client_reflects_filesystem_change_between_calls(tmp_path: Path) -> None:
	targets = tmp_path / "targets"
	targets.mkdir()
	(targets / "a.txt").write_text("")
	(tmp_path / "tasks.py").write_text(_glob_check_tasks_py())
	session = Session(serve.resolve_project(tmp_path), tmp_path, Compat())
	async with create_connected_server_and_client_session(serve.build_server(session)) as client:
		first = await client.call_tool("camas_run", {"task": "check"})
		assert first.isError is False
		assert "PASSED" in _text(first)
		(targets / "a.txt").rename(targets / "b.txt")
		second = await client.call_tool("camas_run", {"task": "check"})
		assert second.isError is False
		assert "PASSED" in _text(second)


async def test_run_via_client_surfaces_broken_edit_between_calls(tmp_path: Path) -> None:
	tasks_py = tmp_path / "tasks.py"
	tasks_py.write_text("from camas import Task\ncheck = Task(('python', '-c', 'pass'))\n")
	session = Session(serve.resolve_project(tmp_path), tmp_path, Compat())
	async with create_connected_server_and_client_session(serve.build_server(session)) as client:
		first = await client.call_tool("camas_run", {"task": "check"})
		assert first.isError is False
		assert "PASSED" in _text(first)
		tasks_py.write_text("raise RuntimeError('boom')\n")
		second = await client.call_tool("camas_run", {"task": "check"})
		assert second.isError is True
		assert "Tasks unavailable" in _text(second)


def _text(result: types.CallToolResult) -> str:
	return "\n".join(block.text for block in result.content if isinstance(block, types.TextContent))


GATE_FIX = Task(("python", "-c", "print('fixed')"), name="fmt", mutates=True)


SETTLES_SAMPLE = Task(
	("python", "-c", "import pathlib; pathlib.Path('sample.py').write_text('clean')"),
	name="settle",
	mutates=True,
)
CLEAN_SAMPLE = Task(
	(
		"python",
		"-c",
		"import pathlib, sys; sys.exit('dirty' in pathlib.Path('sample.py').read_text())",
	),
	name="clean",
)


async def test_gate_call_settles_the_registered_fix_before_it_checks(tmp_path: Path) -> None:
	(tmp_path / "sample.py").write_text("dirty")
	config = Config(default_task=CLEAN_SAMPLE, agent=Claude(fix=SETTLES_SAMPLE))
	session = _session({"clean": CLEAN_SAMPLE}, config, tmp_path)
	result = await serve.call(session, "camas_gate", {})
	assert "CONTINUE" in _text(result)
	assert (tmp_path / "sample.py").read_text() == "clean"


async def test_gate_call_settles_without_agent_format_args(tmp_path: Path) -> None:
	fix = Task(
		("python", "-c", "import pathlib, sys; pathlib.Path('args').write_text(str(sys.argv[1:]))"),
		name="settle",
		mutates=True,
		agent_format=("--json", "raw"),
	)
	session = _session({"lint": PASS}, Config(default_task=PASS, agent=Claude(fix=fix)), tmp_path)
	await serve.call(session, "camas_gate", {})
	assert (tmp_path / "args").read_text() == "[]"


async def test_gate_call_reports_the_fixes_it_was_told_to_skip(tmp_path: Path) -> None:
	(tmp_path / "sample.py").write_text("dirty")
	config = Config(default_task=CLEAN_SAMPLE, agent=Claude(fix=SETTLES_SAMPLE))
	session = _session({"clean": CLEAN_SAMPLE}, config, tmp_path, rich=True)
	request = {"paths": ["sample.py"], "only_scoped_fixes": True}
	result = await serve.call(session, "camas_gate", request)
	assert (tmp_path / "sample.py").read_text() == "dirty"
	rerun = wire.GateResponse.model_validate(result.structuredContent).rerun
	assert rerun is not None
	assert rerun.paths == ("sample.py",)
	assert rerun.only_scoped_fixes


async def test_gate_call_runs_nothing_when_every_path_is_outside_the_repo(tmp_path: Path) -> None:
	"""Neither the fix nor the checks — the headless gate's answer for the same input."""
	(tmp_path / "sample.py").write_text("dirty")
	config = Config(default_task=CLEAN_SAMPLE, agent=Claude(fix=SETTLES_SAMPLE))
	session = _session({"clean": CLEAN_SAMPLE}, config, tmp_path)
	elsewhere = __file__
	result = await serve.call(session, "camas_gate", {"paths": [elsewhere]})
	assert "CONTINUE" in _text(result)
	assert elsewhere in _text(result)
	assert (tmp_path / "sample.py").read_text() == "dirty"


async def test_a_gate_names_each_uncovered_path_at_most_once(tmp_path: Path) -> None:
	names = [f"{i}.md" for i in range(100, 900)]
	for name in names:
		(tmp_path / name).touch()
	scoped = Task("true {paths}", name="scoped", paths="src")
	session = _session({"scoped": scoped}, Config(default_task=scoped), tmp_path, rich=True)
	result = await serve.call(session, "camas_gate", {"paths": names})
	answer = json.dumps(result.structuredContent)
	assert [answer.count(name) for name in names] == [1] * 10 + [0] * 790
	assert "109.md and 790 more" in answer


async def test_gate_call_names_an_fix_that_exited_non_zero(tmp_path: Path) -> None:
	failing_fix = Task(("python", "-c", "raise SystemExit(3)"), name="fmt", mutates=True)
	config = Config(default_task=PASS, agent=Claude(fix=failing_fix))
	session = _session({"lint": PASS}, config, tmp_path)
	text = _text(await serve.call(session, "camas_gate", {}))
	assert "CONTINUE" in text
	assert "The fix (Config.agent.fix) failed before the checks ran — fmt exited 3 —" in text


@pytest.mark.parametrize(
	("fix", "cause"),
	[
		(
			Parallel(Task("fmt {PY}", mutates=True), matrix={"PY": ()}),
			"matrix axis 'PY' is required but unset",
		),
		(Parallel(Task("fmt {PY}", mutates=True), variants=()), "variants"),
	],
)
@pytest.mark.parametrize(("check", "decision"), [(PASS, "continue"), (FAIL, "block")])
async def test_gate_call_names_a_fix_that_cannot_run(
	tmp_path: Path, fix: TaskNode, cause: str, check: Task, decision: str
) -> None:
	config = Config(default_task=check, agent=Claude(fix=fix))
	session = _session({"check": check}, config, tmp_path, rich=True)
	result = await serve.call(session, "camas_gate", {})
	resp = wire.GateResponse.model_validate(result.structuredContent)
	assert resp.decision == decision
	assert resp.fix_note is not None
	assert cause in resp.fix_note
	assert resp.fix_note in _text(result)
	refusal = _text(await serve.call(session, "camas_fix", {}))
	assert refusal.removeprefix("camas_fix: nothing to fix — ") in resp.fix_note


async def test_gate_call_names_a_failed_fix_as_the_author_wrote_it(tmp_path: Path) -> None:
	write_files(tmp_path, "a.py")
	fix = Task(("python", "-c", "raise SystemExit(3)", "{paths}"), paths=".", mutates=True)
	session = _session({"lint": PASS}, Config(default_task=PASS, agent=Claude(fix=fix)), tmp_path)
	text = _text(await serve.call(session, "camas_gate", {"paths": ["a.py"]}))
	assert "python -c raise SystemExit(3) {paths} exited 3" in text


async def test_gate_call_load_error(tmp_path: Path) -> None:
	session = Session(
		LoadErr(source=tmp_path / "tasks.py", exception=RuntimeError("boom")), tmp_path, Compat()
	)
	result = await serve.call(session, "camas_gate", {})
	assert result.isError


async def test_gate_call_invalid_args(tmp_path: Path) -> None:
	node = Parallel(GATE_FIX, PASS)
	session = _session({"all": node}, Config(default_task=node), tmp_path)
	result = await serve.call(session, "camas_gate", {"bogus": 1})
	assert result.isError
	assert "invalid camas_gate arguments" in _text(result)


async def test_gate_call_no_task_no_default_errors(tmp_path: Path) -> None:
	session = _session({"x": PASS}, None, tmp_path)
	result = await serve.call(session, "camas_gate", {})
	assert result.isError


async def test_gate_call_continue_when_checks_pass(tmp_path: Path) -> None:
	node = Parallel(GATE_FIX, PASS)
	session = _session({"all": node}, Config(default_task=node), tmp_path)
	result = await serve.call(session, "camas_gate", {})
	assert not result.isError
	assert "CONTINUE" in _text(result)


async def test_gate_call_block_when_check_fails(tmp_path: Path) -> None:
	node = Parallel(GATE_FIX, FAIL)
	session = _session({"all": node}, Config(default_task=node), tmp_path)
	result = await serve.call(session, "camas_gate", {"task": "all"})
	text = _text(result)
	assert not result.isError
	assert "BLOCK" in text
	assert "bad" in text


async def test_gate_call_unfilled_required_axis_errors(tmp_path: Path) -> None:
	"""A gated check node with an empty-value matrix axis would expand to zero leaves and
	false-green; the gate errors instead of reporting CONTINUE on nothing having run."""
	node = Parallel(Task("echo {version}"), matrix={"version": ()}, name="check")
	session = _session({"check": node}, Config(default_task=node), tmp_path)
	result = await serve.call(session, "camas_gate", {"task": "check"})
	assert result.isError
	assert "required but unset" in _text(result)


async def test_gate_call_nudges_when_failing_leaf_has_no_agent_format(tmp_path: Path) -> None:
	node = Parallel(GATE_FIX, FAIL)
	session = _session({"all": node}, Config(default_task=node), tmp_path)
	result = await serve.call(session, "camas_gate", {"task": "all"})
	text = _text(result)
	assert "Tip:" in text
	assert "agent_format" in text


async def test_gate_call_omits_nudge_when_failing_leaf_has_agent_format(tmp_path: Path) -> None:
	tagged_fail = Task(
		("python", "-c", "import sys; sys.exit(3)"),
		name="bad",
		agent_format=AgentFormat("--quiet", "sarif"),
	)
	node = Parallel(GATE_FIX, tagged_fail)
	session = _session({"all": node}, Config(default_task=node), tmp_path)
	result = await serve.call(session, "camas_gate", {"task": "all"})
	text = _text(result)
	assert "BLOCK" in text
	assert "Tip:" not in text


async def test_gate_call_path_mode_reads_report_file(tmp_path: Path) -> None:
	writer = Task(
		(
			"python",
			"-c",
			"import sys; sys.stderr.write('boom'); open(sys.argv[1], 'w').write('<testsuite><testcase name=\"x\"><error/></testcase></testsuite>'); sys.exit(1)",
		),
		name="writer",
		agent_format=AgentFormat("{report}", "junit"),
	)
	session = _session({"all": Parallel(writer)}, Config(default_task=Parallel(writer)), tmp_path)
	result = await serve.call(session, "camas_gate", {"task": "all"})
	text = _text(result)
	assert '<testcase name="x"><error/>' in text
	assert "boom" not in text


def _files_beside(log: str) -> dict[str, str]:
	return {file.name: file.read_text() for file in Path(log).parent.iterdir()}


async def test_gate_call_logs_a_report_that_a_tool_printed(tmp_path: Path) -> None:
	printer = Task(
		("python", "-c", "print('[' * 1000); raise SystemExit(1)"),
		name="printer",
		agent_format=AgentFormat("", "rdjson", limit=10),
	)
	passes = Task(("python", "-c", "print('fine')"), name="passes")
	node = Parallel(printer, passes)
	session = _session({"all": node}, Config(default_task=node), tmp_path, rich=True)
	result = await serve.call(session, "camas_gate", {})
	diagnostics = wire.GateResponse.model_validate(result.structuredContent).diagnostics
	assert diagnostics is not None
	(envelope,) = diagnostics
	assert envelope.log is not None
	assert envelope.log in envelope.payload
	assert _files_beside(envelope.log) == {"000_printer.log": "[" * 1000 + "\n"}
	assert f"full log: {envelope.log}" in _text(result)


async def test_gate_call_keeps_its_verdict_when_no_log_can_be_written(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	monkeypatch.setattr("tempfile.tempdir", str(tmp_path / "missing"))
	session = _session({"bad": FAIL}, Config(default_task=FAIL), tmp_path, rich=True)
	result = await serve.call(session, "camas_gate", {})
	diagnostics = wire.GateResponse.model_validate(result.structuredContent).diagnostics
	assert diagnostics is not None
	assert [(envelope.payload, envelope.log) for envelope in diagnostics] == [("boom", None)]


async def test_gate_call_with_budget_reports_partition(tmp_path: Path) -> None:
	node = Parallel(GATE_FIX, PASS)
	session = _session({"all": node}, Config(default_task=node), tmp_path)
	result = await serve.call(session, "camas_gate", {"under": 1.0})
	assert not result.isError
	assert "Time budget" in _text(result)


def test_compat_rich_by_default() -> None:
	"""``Compat()`` now defaults to ``emit_structured=True`` (rich by default)."""
	assert Compat().emit_structured is True


def test_compat_plain_in_argv() -> None:
	"""``--plain`` in argv opts out of rich (``emit_structured=False``)."""
	assert (
		Compat(emit_structured="--plain" not in ["camas", "mcp", "--plain"]).emit_structured
		is False
	)


def test_compat_bare_no_plain_is_rich() -> None:
	"""Bare ``camas mcp`` (no ``--plain``) keeps rich (``emit_structured=True``)."""
	assert Compat(emit_structured="--plain" not in ["camas", "mcp"]).emit_structured is True


FIX_TASK = Task(("python", "-c", "print('fixed')"), name="fmt", mutates=True)


async def test_fix_call_no_fix_registered_is_noop(tmp_path: Path) -> None:
	"""No fix node registered → empty RunResponse, no leaves, no error — and the text says
	*no fix node* so the agent knows to register one, not just pass different paths."""
	node = Parallel(FIX_TASK, PASS)
	session = _session({"all": node}, Config(default_task=node), tmp_path)
	result = await serve.call(session, "camas_fix", {})
	assert not result.isError
	text = _text(result)
	assert "nothing to fix" in text
	assert "no fix node registered" in text


async def test_fix_call_with_registered_fix(tmp_path: Path) -> None:
	"""A registered ``Config.agent.fix`` runs successfully."""
	cfg = Config(agent=Claude(fix=FIX_TASK))
	session = _session({"fmt": FIX_TASK}, cfg, tmp_path)
	result = await serve.call(session, "camas_fix", {})
	assert not result.isError
	assert "FIXED" in _text(result)


async def test_fix_call_with_registered_fix_and_paths(tmp_path: Path) -> None:
	"""Fix scoped to paths runs the fix node covering those paths."""
	write_files(tmp_path, "src/a.py")
	cfg = Config(agent=Claude(fix=FIX_TASK))
	session = _session({"fmt": FIX_TASK}, cfg, tmp_path)
	result = await serve.call(session, "camas_fix", {"paths": ["src/a.py"]})
	assert not result.isError


async def test_fix_call_full_run_reports_resolved_commands(tmp_path: Path) -> None:
	"""A full-tree fix (no paths) must report each leaf's command with ``{paths}`` resolved — the
	form the run executed, not the template the author wrote."""
	fix = Task(("python", "-c", "print('fixed')", "{paths}"), name="fmt", paths=".", mutates=True)
	cfg = Config(agent=Claude(fix=fix))
	session = _session({"fmt": fix}, cfg, tmp_path, rich=True)
	result = await serve.call(session, "camas_fix", {})
	assert not result.isError
	assert result.structuredContent is not None
	command = result.structuredContent["leaves"][0]["command"]
	assert "{paths}" not in command
	assert command.endswith(" .")


async def test_fix_call_load_error(tmp_path: Path) -> None:
	session = Session(
		LoadErr(source=tmp_path / "tasks.py", exception=RuntimeError("boom")), tmp_path, Compat()
	)
	result = await serve.call(session, "camas_fix", {})
	assert result.isError


async def test_fix_call_invalid_args(tmp_path: Path) -> None:
	cfg = Config(agent=Claude(fix=FIX_TASK))
	session = _session({"fmt": FIX_TASK}, cfg, tmp_path)
	result = await serve.call(session, "camas_fix", {"bogus": 1})
	assert result.isError
	assert "invalid camas_fix arguments" in _text(result)


async def test_fix_call_unknown_task_errors(tmp_path: Path) -> None:
	session = _session({"fmt": FIX_TASK}, None, tmp_path)
	result = await serve.call(session, "camas_fix", {"task": "nope"})
	assert result.isError
	assert "no task named 'nope'" in _text(result)


async def test_fix_call_with_task_override(tmp_path: Path) -> None:
	"""A named task override runs that task as the fix, ignoring Config.agent.fix."""
	cfg = Config(agent=Claude(fix=FIX_TASK))
	session = _session({"fmt": FIX_TASK, "lint": PASS}, cfg, tmp_path)
	result = await serve.call(session, "camas_fix", {"task": "lint"})
	assert not result.isError
	assert "FIXED" in _text(result)


async def test_fix_call_tool_is_in_round_trip(tmp_path: Path) -> None:
	"""``camas_fix`` appears in the tool list via the in-memory server."""
	session = _session({"fmt": FIX_TASK}, None, tmp_path)
	async with create_connected_server_and_client_session(serve.build_server(session)) as client:
		listed = await client.list_tools()
		names = {t.name for t in listed.tools}
		assert "camas_fix" in names


async def test_in_memory_round_trip_includes_fix_tool(tmp_path: Path) -> None:
	"""The full round trip tool list now has 9 tools including camas_github_matrix."""
	session = _session({"lint": PASS}, Config(default_task=PASS), tmp_path)
	async with create_connected_server_and_client_session(serve.build_server(session)) as client:
		listed = await client.list_tools()
		assert {t.name for t in listed.tools} == {
			"camas_list",
			"camas_run",
			"camas_check",
			"camas_docs",
			"camas_gate",
			"camas_fix",
			"camas_init",
			"camas_github_matrix",
			"camas_command",
		}


def test_list_call_prepends_version_warning(tmp_path: Path) -> None:
	session = _session({"lint": PASS}, None, tmp_path)
	session.version_warning = "WARNING: version mismatch"
	result = serve.list_call(session, {})
	assert result.isError is False
	text = _text(result)
	assert text.startswith("WARNING: version mismatch")


def test_docs_call_prepends_version_warning(tmp_path: Path) -> None:
	session = _session({}, None, tmp_path)
	session.version_warning = "WARNING: version mismatch"
	result = serve.docs_call(session)
	assert result.isError is False
	text = _text(result)
	assert text.startswith("WARNING: version mismatch")


def test_check_call_prepends_version_warning(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	(tmp_path / "tasks.py").write_text(
		'# /// script\n# dependencies = ["camas==999.0.0"]\n# ///\n' + _VALID_TASKS
	)
	monkeypatch.setattr("camas.mcp.result.run_typecheck", _fixed_checker(CheckerOk("ty")))
	session = Session(serve.resolve_project(tmp_path), tmp_path, Compat())
	result = serve.check_call(session)
	assert result.isError is False
	assert _text(result).startswith("camas ")
	assert "does not satisfy tasks.py pin ==999.0.0" in _text(result)


async def test_run_call_prepends_version_warning(tmp_path: Path) -> None:
	session = _session({"lint": PASS}, None, tmp_path)
	session.version_warning = "WARNING: version mismatch"
	result = await serve.call(session, "camas_run", {"task": "lint"})
	assert not result.isError
	assert _text(result).startswith("WARNING: version mismatch")


async def test_gate_call_prepends_version_warning(tmp_path: Path) -> None:
	session = _session({"lint": PASS}, Config(default_task=PASS), tmp_path)
	session.version_warning = "WARNING: version mismatch"
	result = await serve.call(session, "camas_gate", {})
	assert not result.isError
	assert _text(result).startswith("WARNING: version mismatch")


async def test_fix_call_prepends_version_warning(tmp_path: Path) -> None:
	cfg = Config(agent=Claude(fix=FIX_TASK))
	session = _session({"fmt": FIX_TASK}, cfg, tmp_path)
	session.version_warning = "WARNING: version mismatch"
	result = await serve.call(session, "camas_fix", {})
	assert not result.isError
	assert _text(result).startswith("WARNING: version mismatch")


async def test_fix_call_scoped_none_returns_empty_run(tmp_path: Path) -> None:
	"""camas_fix with paths that no fix leaf covers → empty RunResponse (no-op, not an error),
	and the text says *no fix leaf covers the paths* (distinct from no fix node registered)."""
	write_files(tmp_path, "docs/readme.md")
	fix_node = Task("echo {paths}", name="fmt", mutates=True, paths="src")
	cfg = Config(agent=Claude(fix=fix_node))
	session = _session({"fmt": fix_node}, cfg, tmp_path)
	result = await serve.call(session, "camas_fix", {"paths": ["docs/readme.md"]})
	assert not result.isError
	text = _text(result)
	assert "nothing to fix" in text
	assert "no fix leaf covers the paths" in text
	assert "no fix node registered" not in text


async def test_fix_call_unfilled_required_axis_reports_cause(tmp_path: Path) -> None:
	"""A fix node with an empty-value matrix axis expands to zero leaves; the cause names the
	required axis, not the misleading 'no fix leaf covers the paths'."""
	fix_node = Parallel(Task("echo {version}"), matrix={"version": ()}, name="fmt")
	cfg = Config(agent=Claude(fix=fix_node))
	session = _session({"fmt": fix_node}, cfg, tmp_path)
	result = await serve.call(session, "camas_fix", {})
	assert not result.isError
	text = _text(result)
	assert "nothing to fix" in text
	assert "required but unset" in text
	assert "no fix leaf covers the paths" not in text


async def test_github_matrix_call_dispatches_via_call(tmp_path: Path) -> None:
	session = _session({"m": _MATRIX}, None, tmp_path)
	result = await serve.call(session, "camas_github_matrix", {"task": "m"})
	assert result.isError is False
	assert "strategy.matrix" in _text(result)


def test_github_matrix_call_emits_compact_and_pretty(tmp_path: Path) -> None:
	session = _session({"m": _MATRIX}, None, tmp_path)
	result = serve.github_matrix_call(session, {"task": "m"})
	assert result.isError is False
	text = _text(result)
	assert '{"PY":["3.13","3.14"]}' in text
	assert "$GITHUB_OUTPUT" in text


def test_github_matrix_call_structured_when_rich(tmp_path: Path) -> None:
	session = _session({"m": _MATRIX}, None, tmp_path, rich=True)
	result = serve.github_matrix_call(session, {"task": "m"})
	assert result.structuredContent is not None
	assert result.structuredContent["task"] == "m"
	assert result.structuredContent["matrix"] == {"PY": ["3.13", "3.14"]}


def test_github_matrix_call_override_pins_axis(tmp_path: Path) -> None:
	session = _session({"m": _MATRIX}, None, tmp_path, rich=True)
	result = serve.github_matrix_call(session, {"task": "m", "matrix_overrides": {"PY": ["3.14"]}})
	assert result.structuredContent is not None
	assert result.structuredContent["matrix"] == {"PY": ["3.14"]}


def test_github_matrix_call_reports_the_shape_and_job_command(tmp_path: Path) -> None:
	"""The response carries which projection was emitted and the run: line it pairs with, so an
	agent writing the workflow can pin the shape instead of re-deriving it."""
	session = _session({"m": _MATRIX}, None, tmp_path, rich=True)
	result = serve.github_matrix_call(session, {"task": "m"})
	assert result.structuredContent is not None
	assert result.structuredContent["shape"] == "axes"
	assert result.structuredContent["job_command"] == "camas <task> --PY ${{ matrix.PY }}"


def test_github_matrix_call_emits_variants_as_include(tmp_path: Path) -> None:
	coupled = Parallel(
		Task("build {target}"),
		variants=({"target": "wasm", "tool": "emcc"}, {"target": "native", "tool": "clang"}),
		name="port",
	)
	session = _session({"port": coupled}, None, tmp_path, rich=True)
	result = serve.github_matrix_call(session, {"task": "port"})
	assert result.structuredContent is not None
	assert result.structuredContent["shape"] == "variants"
	assert result.structuredContent["matrix"] == {
		"include": [
			{"target": "wasm", "tool": "emcc"},
			{"target": "native", "tool": "clang"},
		]
	}
	assert "--target ${{ matrix.target }}" in result.structuredContent["job_command"]


def test_github_matrix_call_emits_one_job_per_child(tmp_path: Path) -> None:
	build, lint = Task("make build"), Task("make lint")
	session = _session(
		{"build": build, "lint": lint, "ci": Parallel(build, lint)}, None, tmp_path, rich=True
	)
	result = serve.github_matrix_call(session, {"task": "ci"})
	assert result.structuredContent is not None
	assert result.structuredContent["shape"] == "tasks"
	assert result.structuredContent["matrix"] == {"task": ["build", "lint"]}
	assert result.structuredContent["job_command"] == "camas ${{ matrix.task }}"


def test_github_matrix_call_pinned_shape_that_does_not_fit_is_tool_error(tmp_path: Path) -> None:
	session = _session({"m": _MATRIX}, None, tmp_path)
	result = serve.github_matrix_call(session, {"task": "m", "shape": "tasks"})
	assert result.isError is True


def test_github_matrix_call_variants_override_filters_bundles(tmp_path: Path) -> None:
	coupled = Parallel(
		Task("build {target}"),
		variants=({"target": "wasm", "tool": "emcc"}, {"target": "native", "tool": "clang"}),
		name="port",
	)
	session = _session({"port": coupled}, None, tmp_path, rich=True)
	result = serve.github_matrix_call(
		session, {"task": "port", "matrix_overrides": {"target": ["wasm"]}}
	)
	assert result.structuredContent is not None
	assert result.structuredContent["matrix"] == {"include": [{"target": "wasm", "tool": "emcc"}]}


def test_list_reports_variants_beside_the_axes(tmp_path: Path) -> None:
	"""camas_list must not present coupled bundles as a cross product."""
	coupled = Parallel(
		Task("build {target}"),
		variants=({"target": "wasm", "tool": "emcc"}, {"target": "native", "tool": "clang"}),
		matrix={"PROFILE": ("debug",)},
		name="port",
	)
	resp = to_list_response({"port": coupled})
	info = next(t for t in resp.tasks if t.name == "port")
	assert info.variants == [
		{"target": "wasm", "tool": "emcc"},
		{"target": "native", "tool": "clang"},
	]
	assert info.matrix_axes == {
		"PROFILE": ["debug"],
		"target": ["wasm", "native"],
		"tool": ["emcc", "clang"],
	}


async def test_run_call_empty_variants_is_tool_error(tmp_path: Path) -> None:
	"""variants=() expands to nothing; the MCP run path reports it instead of a silent no-op."""
	node = Parallel(Task("echo hi"), variants=(), name="qemu")
	session = _session({"qemu": node}, None, tmp_path)
	result = await serve.call(session, "camas_run", {"task": "qemu"})
	assert result.isError is True
	assert "declares no variant" in _text(result)


def test_github_matrix_call_unknown_override_axis_is_tool_error(tmp_path: Path) -> None:
	session = _session({"m": _MATRIX}, None, tmp_path)
	result = serve.github_matrix_call(session, {"task": "m", "matrix_overrides": {"XX": ["1"]}})
	assert result.isError is True


def test_github_matrix_call_no_matrix_is_tool_error(tmp_path: Path) -> None:
	session = _session({"lint": PASS}, None, tmp_path)
	result = serve.github_matrix_call(session, {"task": "lint"})
	assert result.isError is True
	assert "no matrix axes" in _text(result)


def test_github_matrix_call_unknown_task_is_tool_error(tmp_path: Path) -> None:
	session = _session({"m": _MATRIX}, None, tmp_path)
	result = serve.github_matrix_call(session, {"task": "nope"})
	assert result.isError is True
	assert "no task named 'nope'" in _text(result)


def test_github_matrix_call_no_task_uses_default(tmp_path: Path) -> None:
	session = _session({"m": _MATRIX}, Config(default_task=_MATRIX), tmp_path)
	result = serve.github_matrix_call(session, {})
	assert result.isError is False
	assert "3.13" in _text(result)


def test_github_matrix_call_no_task_no_default_is_tool_error(tmp_path: Path) -> None:
	session = _session({"m": _MATRIX}, None, tmp_path)
	result = serve.github_matrix_call(session, {})
	assert result.isError is True
	assert "no project default_task" in _text(result)


def test_github_matrix_call_validation_error_is_tool_error(tmp_path: Path) -> None:
	session = _session({"m": _MATRIX}, None, tmp_path)
	result = serve.github_matrix_call(session, {"matrix_overrides": "nope"})
	assert result.isError is True
	assert "invalid camas_github_matrix arguments" in _text(result)


def test_github_matrix_call_load_error(tmp_path: Path) -> None:
	session = Session(
		LoadErr(source=tmp_path / "tasks.py", exception=RuntimeError("boom")), tmp_path, Compat()
	)
	result = serve.github_matrix_call(session, {"task": "m"})
	assert result.isError is True


def test_github_matrix_call_prepends_version_warning(tmp_path: Path) -> None:
	session = _session({"m": _MATRIX}, None, tmp_path)
	session.version_warning = "WARNING: version mismatch"
	result = serve.github_matrix_call(session, {"task": "m"})
	assert not result.isError
	assert _text(result).startswith("WARNING: version mismatch")


GATE_SCOPED = Task(("python", "-c", "print('ok')", "{paths}"), name="scoped", paths="src")


def _observed_session(tasks: dict[str, TaskNode], config: Config | None, base: Path) -> Session:
	"""A session over a project that keeps a camas directory — the condition for observing a run at
	all, and what ``camas --init`` / ``camas mcp init`` leave behind. The run path happens to create
	it as a side effect of writing logs; the gate writes none, so these say it outright.
	"""
	timings.ensure_camas_dir(base / ".camas")
	return _session(tasks, config, base)


async def test_gate_call_records_timing(tmp_path: Path) -> None:
	"""#218: a gate has to budget from its own runs, and it was recording none of them — so a leaf
	that only ever runs in the gate stayed unmeasured forever and ``--under`` ran it every turn.
	"""
	node = Parallel(PASS)
	session = _observed_session({"all": node}, Config(default_task=node), tmp_path)
	await serve.call(session, "camas_gate", {})
	assert timings.load(session.camas_dir)[timings.CacheKey("lint", 0)].samples == 1


async def test_gate_call_records_a_failing_leaf(tmp_path: Path) -> None:
	"""The leaf #218 is about: it fails every time, so only a recorded duration can ever budget it
	out of the gate.
	"""
	node = Parallel(FAIL)
	session = _observed_session({"all": node}, Config(default_task=node), tmp_path)
	await serve.call(session, "camas_gate", {})
	assert timings.load(session.camas_dir)[timings.CacheKey("bad", 0)].samples == 1


async def test_gate_call_records_a_scopable_leaf_at_the_scope_it_ran(tmp_path: Path) -> None:
	write_files(tmp_path, "a.py", "b.py")
	node = Parallel(Task(("python", "-c", "pass", "{paths}"), name="lint", paths="."))
	session = _observed_session({"all": node}, Config(default_task=node), tmp_path)
	await serve.call(session, "camas_gate", {"paths": ["a.py", "b.py"]})
	assert set(timings.load(session.camas_dir)) == {timings.CacheKey("lint", 2)}


async def test_gate_call_records_a_leaf_that_ignores_the_paths_at_scope_zero(
	tmp_path: Path,
) -> None:
	"""Its command does not take the changed paths, so its cost does not vary with them and one
	observation serves every change size — rather than one per bucket the project gates at.
	"""
	write_files(tmp_path, "a.py", "b.py")
	node = Parallel(PASS)
	session = _observed_session({"all": node}, Config(default_task=node), tmp_path)
	await serve.call(session, "camas_gate", {"paths": ["a.py", "b.py"]})
	assert set(timings.load(session.camas_dir)) == {timings.CacheKey("lint", 0)}


async def test_gate_call_records_nothing_when_no_leaf_ran(tmp_path: Path) -> None:
	write_files(tmp_path, "other/x.py")
	node = Parallel(GATE_SCOPED)
	session = _observed_session({"all": node}, Config(default_task=node), tmp_path)
	await serve.call(session, "camas_gate", {"paths": ["other/x.py"]})
	assert timings.load(session.camas_dir) == {}


async def test_fix_call_records_timing(tmp_path: Path) -> None:
	cfg = Config(agent=Claude(fix=FIX_TASK))
	session = _observed_session({"fmt": FIX_TASK}, cfg, tmp_path)
	await serve.call(session, "camas_fix", {})
	assert timings.load(session.camas_dir)


NAMELESS_SCOPED = Task(("python", "-c", "pass", "{paths}"), paths=".")


async def test_run_under_with_paths_reads_the_observation_it_recorded(tmp_path: Path) -> None:
	"""#218/#224 for a nameless leaf under ``--under --paths``: budgeting the *scoped* tree looked up
	the path-injected label while recording used the canonical one, so the leaf was untimed forever.
	Two runs: the first records, the second must find it rather than call it unmeasured.
	"""
	write_files(tmp_path, "a.py")
	node = Parallel(NAMELESS_SCOPED, name="check")
	timings.ensure_camas_dir(tmp_path / ".camas")
	session = _session({"check": node}, Config(default_task=node), tmp_path, rich=True)
	await serve.call(session, "camas_run", {"task": "check", "paths": ["a.py"], "under": 60})
	assert set(timings.load(session.camas_dir)) == {timings.CacheKey("python -c pass .", 1)}
	result = await serve.call(
		session, "camas_run", {"task": "check", "paths": ["a.py"], "under": 60}
	)
	assert result.structuredContent is not None
	budget = result.structuredContent["budget"]
	assert budget["unmeasured"] == []
	assert budget["selected"] == ["python -c pass {paths}"]


async def test_fix_call_paths_all_outside_repo_fixes_nothing(tmp_path: Path) -> None:
	"""Paths that all normalize away are not the same as passing none — running the whole fix tree
	over an unrelated edit is what the scoping was asked to prevent.
	"""
	cfg = Config(agent=Claude(fix=FIX_TASK))
	session = _observed_session({"fmt": FIX_TASK}, cfg, tmp_path)
	result = await serve.call(session, "camas_fix", {"paths": [__file__]})
	assert not result.isError
	assert "nothing to fix" in _text(result)


async def test_run_with_args_records_under_the_pre_passthrough_identity(tmp_path: Path) -> None:
	"""The carried identity is computed before the passthrough rewrite, so a nameless leaf's
	timing lands under its own command — the label a later budget reads — not the
	args-appended one nothing ever reads."""
	session = _observed_session({"lint": Task("echo hi")}, None, tmp_path)
	result = await serve.call(session, "camas_run", {"task": "lint", "args": ["there"]})
	assert not result.isError
	cache = timings.load(session.camas_dir)
	assert timings.CacheKey("echo hi", 0) in cache
	assert timings.CacheKey("echo hi there", 0) not in cache


async def test_run_args_on_a_multi_leaf_task_is_an_error(tmp_path: Path) -> None:
	"""Passthrough args apply only to a single-leaf task; the error surfaces from the run path now
	that resolve_run_node no longer applies them."""
	session = _observed_session({"grp": Parallel(Task("echo a"), Task("echo b"))}, None, tmp_path)
	result = await serve.call(session, "camas_run", {"task": "grp", "args": ["-x"]})
	assert result.isError
	assert "only apply to Task" in _text(result)


async def test_run_budget_paths_all_outside_repo_runs_nothing(tmp_path: Path) -> None:
	"""With a budget, unusable paths are rejected before any keying walk — nothing runs."""
	session = _observed_session({"lint": Task("echo hi", name="lint")}, None, tmp_path)
	result = await serve.call(
		session, "camas_run", {"task": "lint", "paths": [__file__], "under": 5.0}
	)
	assert not result.isError
	assert "nothing to run" in _text(result)


AGENT_ONLY_LINT = Pipe(
	Task(
		("python", "-c", "import sys; print(sys.argv[1:])"),
		name="producer",
		agent_format=("--json", "raw"),
	),
	Task(
		(
			"python",
			"-c",
			"import sys; print('converter got:', sys.stdin.read().strip()); sys.exit(1)",
		),
		name="converter",
	),
	agent_only=True,
	name="lint",
)

_TOUCH = "import pathlib, sys; pathlib.Path(sys.argv[1]).touch()"

AGENT_ONLY_FIX = Pipe(
	Task(("python", "-c", _TOUCH, "produced"), name="produce"),
	Task(("python", "-c", _TOUCH, "converted"), name="convert"),
	agent_only=True,
	name="fix",
)


@pytest.mark.parametrize("budget", [{}, {"under": 5.0}])
async def test_run_call_keeps_an_agent_only_pipe_whole_with_its_agent_format_args(
	tmp_path: Path, budget: dict[str, float]
) -> None:
	session = _session({"lint": AGENT_ONLY_LINT}, None, tmp_path, rich=True)
	result = await serve.run_call(session, {"task": "lint", **budget})
	resp = wire.RunResponse.model_validate(result.structuredContent)
	assert _leaf_names(result) == ["producer", "converter"]
	assert resp.diagnostics is not None
	assert [(e.name, e.payload) for e in resp.diagnostics] == [
		("lint", "converter got: ['--json']")
	]


@pytest.mark.parametrize("budget", [{}, {"under": 5.0}])
async def test_run_call_dry_run_plans_an_agent_run_and_creates_no_file(
	tmp_path: Path, budget: dict[str, float]
) -> None:
	path_mode = Task("pytest", name="t", agent_format=("--junitxml {report}", "junit"))
	node = Parallel(AGENT_ONLY_LINT, path_mode)
	session = _session({"all": node}, None, tmp_path, rich=True)
	result = await serve.run_call(session, {"task": "all", "dry_run": True, **budget})
	resp = wire.RunResponse.model_validate(result.structuredContent)
	assert resp.tree is not None
	producer, converter, path_leaf = (line for line in resp.tree.splitlines() if ": " in line)
	assert producer.endswith(" --json")
	assert "converter: " in converter
	assert path_leaf.endswith("t: pytest --junitxml {report}")
	assert "pytest --junitxml {report}" in _text(result)
	assert resp.diagnostics is None
	assert _files_under(tmp_path) == []


def _files_under(directory: Path) -> list[Path]:
	return [path for path in directory.rglob("*") if path.is_file()]


async def test_run_call_puts_agent_format_args_before_passthrough_args(tmp_path: Path) -> None:
	echo = Task(
		("python", "-c", "import sys; print(sys.argv[1:]); sys.exit(1)"),
		name="echo",
		agent_format=("--format json", "raw"),
	)
	session = _session({"echo": echo}, None, tmp_path, rich=True)
	arguments = {"task": "echo", "args": ["--", "-D"]}
	text = _text(await serve.run_call(session, arguments))
	assert "['--format', 'json', '--', '-D']" in text
	planned = await serve.run_call(session, {**arguments, "dry_run": True})
	assert planned.structuredContent is not None
	assert planned.structuredContent["tree"].endswith("--format json -- -D")


@pytest.mark.parametrize("limit", [8000, 60])
async def test_run_call_reads_the_report_from_the_runs_log_directory(
	tmp_path: Path, limit: int
) -> None:
	document = '<testsuite><testcase name="x"><error message="boom"/></testcase></testsuite>'
	writer = Task(
		(
			"python",
			"-c",
			f"import sys; print('noise'); open(sys.argv[1], 'w').write('{document}'); sys.exit(1)",
		),
		name="writer",
		agent_format=AgentFormat("{report}", "junit", limit),
	)
	session = _session({"writer": writer}, None, tmp_path, rich=True)
	result = await serve.run_call(session, {"task": "writer"})
	resp = wire.RunResponse.model_validate(result.structuredContent)
	assert resp.diagnostics is not None
	(envelope,) = resp.diagnostics
	assert (envelope.output_kind, envelope.payload) == (
		("junit", document) if limit == 8000 else ("raw", "1 of 1 test failed\nx\n  boom")
	)
	assert envelope.log is not None
	beside = _files_beside(envelope.log)
	assert Path(envelope.log).parent == tmp_path / ".camas" / "runs" / "writer" / "1"
	assert beside == {Path(envelope.log).name: document, "000_writer.log": "noise\n"}


async def test_run_call_points_an_over_limit_payload_at_the_run_log(tmp_path: Path) -> None:
	lint = Task(
		("python", "-c", "print('x' * 80); raise SystemExit(1)"),
		name="lint",
		agent_format=AgentFormat("", "rdjson", 60),
	)
	session = _session({"lint": lint}, None, tmp_path, rich=True)
	result = await serve.run_call(session, {"task": "lint"})
	diagnostics = wire.RunResponse.model_validate(result.structuredContent).diagnostics
	assert diagnostics is not None
	(envelope,) = diagnostics
	log = tmp_path / ".camas" / "runs" / "lint" / "1" / "000_lint.log"
	assert (envelope.output_kind, envelope.log) == ("rdjson", str(log))
	assert envelope.payload.endswith(str(log))
	assert log.read_text() == "x" * 80 + "\n"


@pytest.mark.parametrize("budget", [{}, {"under": 60.0}])
async def test_run_call_times_an_agent_format_leaf_as_written(
	tmp_path: Path, budget: dict[str, float]
) -> None:
	leaf = Task("python -c pass {paths}", paths=".", agent_format=("--out {report}", "junit"))
	session = _session({"t": leaf}, None, tmp_path)
	await serve.run_call(session, {"task": "t", **budget})
	assert set(timings.load(session.camas_dir)) == {timings.CacheKey("python -c pass .", 0)}


@pytest.mark.parametrize("scope", [{"paths": ["b.txt"]}, {"paths": ["../b.txt"]}])
@pytest.mark.parametrize("budget", [{}, {"under": 60.0}])
@pytest.mark.parametrize(
	("mode", "expected"),
	[({}, ()), ({"verbosity": "summary"}, None), ({"dry_run": True}, None)],
)
async def test_run_call_that_covers_nothing_has_the_diagnostics_of_its_mode(
	tmp_path: Path,
	scope: dict[str, object],
	budget: dict[str, object],
	mode: dict[str, object],
	expected: tuple[wire.AgentEnvelope, ...] | None,
) -> None:
	write_files(tmp_path, "b.txt", "project/b.txt")
	leaf = Task("python -c pass {paths}", paths=lambda _: ())
	session = _session({"t": leaf}, None, tmp_path / "project", rich=True)
	result = await serve.run_call(session, {"task": "t", **scope, **budget, **mode})
	resp = wire.RunResponse.model_validate(result.structuredContent)
	assert (resp.leaves, resp.diagnostics) == ((), expected)


async def test_fix_call_reports_and_logs_its_failure_without_agent_format(tmp_path: Path) -> None:
	fix = Task(
		("python", "-c", "import sys; print(sys.argv[1:]); sys.exit(1)"),
		name="fmt",
		agent_format=("--rdjson", "rdjson"),
	)
	session = _session({"fmt": fix}, Config(agent=Claude(fix=fix)), tmp_path, rich=True)
	result = await serve.call(session, "camas_fix", {})
	resp = wire.RunResponse.model_validate(result.structuredContent)
	assert resp.diagnostics is not None
	(envelope,) = resp.diagnostics
	assert (envelope.name, envelope.output_kind, envelope.payload) == ("fmt", "raw", "[]")
	log = tmp_path / ".camas" / "runs" / "fmt" / "1" / "000_fmt.log"
	assert envelope.log == str(log)
	assert _logged_names(result) == ["fmt"]
	assert "FIX FAILED" in _text(result)
	assert "Failures:\n  fmt (exit 1, raw)\n    []" in _text(result)


async def test_fix_call_collapses_an_agent_only_pipe_to_its_first_stage(tmp_path: Path) -> None:
	session = _session({"fix": AGENT_ONLY_FIX}, Config(agent=Claude(fix=AGENT_ONLY_FIX)), tmp_path)
	assert "FIXED" in _text(await serve.call(session, "camas_fix", {}))
	assert (tmp_path / "produced").exists()
	assert not (tmp_path / "converted").exists()


async def test_gate_call_settles_an_agent_only_fix_pipe_as_its_first_stage(tmp_path: Path) -> None:
	config = Config(default_task=PASS, agent=Claude(fix=AGENT_ONLY_FIX))
	session = _session({"lint": PASS}, config, tmp_path)
	assert "CONTINUE" in _text(await serve.call(session, "camas_gate", {}))
	assert (tmp_path / "produced").exists()
	assert not (tmp_path / "converted").exists()


async def test_gate_call_keeps_an_agent_only_pipe_whole_with_its_agent_format_args(
	tmp_path: Path,
) -> None:
	session = _session({"lint": AGENT_ONLY_LINT}, Config(default_task=AGENT_ONLY_LINT), tmp_path)
	text = _text(await serve.call(session, "camas_gate", {}))
	assert "BLOCK" in text
	assert "converter got: ['--json']" in text


def test_gate_dry_run_shows_the_agent_format_args() -> None:
	leaf = Task("pytest {paths}", paths=".", agent_format=("--junitxml {report}", "junit"))
	text = serve.gate_dry_run_text(leaf, ("a.py",), None, Path("unused"))
	assert "pytest {paths}: pytest a.py --junitxml {report}" in text


def test_github_matrix_call_emits_an_agent_only_pipe_child_as_its_own_job(tmp_path: Path) -> None:
	other = Task("make other", name="other")
	session = _session(
		{"lint": AGENT_ONLY_LINT, "other": other, "ci": Parallel(AGENT_ONLY_LINT, other)},
		None,
		tmp_path,
		rich=True,
	)
	result = serve.github_matrix_call(session, {"task": "ci"})
	assert result.structuredContent is not None
	assert result.structuredContent["matrix"] == {"task": ["lint", "other"]}


@pytest.mark.parametrize(
	("tool", "budget"), [("camas_run", {}), ("camas_run", {"under": 60.0}), ("camas_fix", {})]
)
@pytest.mark.parametrize("paths", [[], ["a.py"]])
async def test_an_unnamed_leaf_keeps_its_name_in_every_scope(
	tmp_path: Path, tool: str, budget: dict[str, float], paths: list[str]
) -> None:
	write_files(tmp_path, *paths)
	leaf = Task(("python", "-c", "print('x')", "{paths}"), paths=".")
	session = _session({"t": Parallel(leaf)}, None, tmp_path, rich=True)
	result = await serve.call(session, tool, {"task": "t", "paths": paths, **budget})
	assert _leaf_names(result) == ["python -c print('x') {paths}"]
	assert result.structuredContent is not None
	assert result.structuredContent["leaves"][0]["command"].endswith(paths[0] if paths else ".")


@pytest.mark.parametrize(
	("tool", "budget"),
	[("camas_run", {}), ("camas_run", {"under": 60.0}), ("camas_gate", {}), ("camas_fix", {})],
)
async def test_a_missing_path_is_an_error(
	tmp_path: Path, tool: str, budget: dict[str, float]
) -> None:
	session = _session({"t": Parallel(_SCOPED_SRC)}, None, tmp_path)
	result = await serve.call(session, tool, {"task": "t", "paths": ["typo"], **budget})
	assert result.isError
	assert f"{tool}: paths: no such file or folder in {tmp_path}: typo;" in _text(result)


async def test_run_call_says_that_an_uncovered_path_is_deleted(tmp_path: Path) -> None:
	write_files(tmp_path, "gone.py")
	track_files(tmp_path, "gone.py")
	(tmp_path / "gone.py").unlink()
	session = _session({"lint": Task("ruff {paths}")}, None, tmp_path)
	result = await serve.run_call(session, {"task": "lint", "paths": ["gone.py"]})
	assert "No task leaf covers gone.py (deleted)" in _text(result)


@pytest.mark.skipif(sys.platform != "linux", reason="other systems refuse the name")
@pytest.mark.parametrize(
	("tool", "arguments", "failed"),
	[
		("camas_run", {"task": "t"}, False),
		("camas_run", {"task": "t", "paths": ["missing.py"]}, True),
		("camas_run", {"task": "t", "root": "/missing"}, True),
		("camas_gate", {"task": "t", "paths": ["missing.py"]}, True),
	],
)
async def test_a_reply_that_names_a_folder_that_is_not_text(
	tool: str, arguments: dict[str, Any], failed: bool, tmp_path: Path
) -> None:
	project = tmp_path / "caf\udce9"
	project.mkdir()
	(project / "tasks.py").write_text(
		"from camas import Task\n"
		"t = Task(('python', '-c', 'pass', __file__, '{paths}'), paths='.')\n",
		encoding="utf-8",
	)
	server = serve.build_server(_resolved_session(project, rich=True))
	async with create_connected_server_and_client_session(server) as client:
		result = await client.call_tool(tool, arguments)
	assert result.isError is failed
	assert "caf?" in result.model_dump_json()
