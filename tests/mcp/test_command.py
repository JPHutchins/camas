# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

"""camas_command (#368): a Command run captured, behind its own tool."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
from mcp import types

from camas import Command, Config, Param, Pipe, Task
from camas.main.state import LoadErr, LoadOk
from camas.mcp import serve
from camas.mcp.catalog import to_list_response
from camas.mcp.result import to_check_response
from camas.mcp.serve import Compat, Session, ToolName

if TYPE_CHECKING:
	from camas.v0.task import TaskNode

ECHO_STDIN = Task(("python", "-c", "import sys; print(sys.stdin.read().upper(), end='')"))


def _session(
	commands: dict[str, Command],
	base: Path,
	*,
	tasks: dict[str, TaskNode] | None = None,
	config: Config | None = None,
) -> Session:
	state = LoadOk(
		tasks=tasks or {},
		source=base / "tasks.py",
		scope_effects={},
		config=config,
		commands=commands,
	)
	return Session(state, base, Compat(emit_structured=False))


def _text(result: types.CallToolResult) -> str:
	return "\n".join(c.text for c in result.content if isinstance(c, types.TextContent))


async def test_camas_command_runs_captured_and_logs(tmp_path: Path) -> None:
	session = _session({"hi": Command(Task(("python", "-c", "print('flashed')")))}, tmp_path)
	result = await serve.call(session, ToolName.COMMAND.value, {"name": "hi"})
	assert result.isError is False
	text = _text(result)
	assert text.startswith("camas_command 'hi': PASSED")
	assert "flashed" in text
	assert (tmp_path / ".camas" / "runs" / "hi" / "1").is_dir()


async def test_camas_command_feeds_input_and_args(tmp_path: Path) -> None:
	commands = {
		"leaf": Command(ECHO_STDIN),
		"piped": Command(
			Pipe(ECHO_STDIN, Task(("python", "-c", "import sys; print(sys.stdin.read()[::-1])")))
		),
		"argv": Command(Task(("python", "-c", "import sys; print(*sys.argv[1:])"))),
	}
	session = _session(commands, tmp_path, config=Config(leaf_color=False))
	leaf = await serve.call(session, "camas_command", {"name": "leaf", "input": "y\n"})
	assert "Y" in _text(leaf)
	piped = await serve.call(session, "camas_command", {"name": "piped", "input": "ab"})
	assert "BA" in _text(piped)
	argv = await serve.call(session, "camas_command", {"name": "argv", "args": ["-q", "x"]})
	assert "-q x" in _text(argv)


async def test_camas_command_collapses_an_agent_only_pipe_to_its_producer(tmp_path: Path) -> None:
	report = Pipe(
		Task(("python", "-c", "print('produced')")),
		Task(("python", "-c", "import sys; sys.stdin.read(); print('converted')")),
		agent_only=True,
	)
	session = _session({"report": Command(report)}, tmp_path, config=Config(leaf_color=False))
	result = await serve.call(session, "camas_command", {"name": "report"})
	assert result.isError is False
	assert "produced" in _text(result)
	assert "converted" not in _text(result)


async def test_camas_command_reports_the_paths_it_ran_with(tmp_path: Path) -> None:
	scope = Command(Task(("python", "-c", "pass", "{paths}")))
	session = replace(_session({"scope": scope}, tmp_path), compat=Compat())
	result = await serve.call(session, "camas_command", {"name": "scope"})
	assert "ok     python -c pass {paths} (" in _text(result)
	assert result.structuredContent is not None
	assert result.structuredContent["leaves"][0]["command"] == "python -c pass ."


async def test_camas_command_reports_a_failure_raw(tmp_path: Path) -> None:
	fails = Task(
		("python", "-c", "import sys; [print(i) for i in range(80)]; sys.exit(len(sys.argv))"),
		agent_format=("--rdjson", "rdjson"),
	)
	session = replace(_session({"flash": Command(fails)}, tmp_path), compat=Compat())
	result = await serve.call(session, "camas_command", {"name": "flash"})
	assert result.structuredContent is not None
	(envelope,) = result.structuredContent["diagnostics"]
	assert (envelope["exit_code"], envelope["output_kind"]) == (1, "raw")
	assert (envelope["payload"].splitlines(), envelope["truncated"]) == (
		[str(i) for i in range(30, 80)],
		True,
	)
	assert Path(envelope["log"]).name.startswith("000_")


@pytest.mark.parametrize("lines", [50, 51])
async def test_camas_command_keeps_the_last_lines_of_a_pass(tmp_path: Path, lines: int) -> None:
	prints = Task(("python", "-c", f"[print(i) for i in range({lines})]"), name="prints")
	session = replace(_session({"flash": Command(prints)}, tmp_path), compat=Compat())
	result = await serve.call(session, "camas_command", {"name": "flash"})
	assert result.structuredContent is not None
	(leaf,) = result.structuredContent["leaves"]
	last = [str(i) for i in range(lines - 50, lines)]
	note = f"… earlier output truncated; full output: {leaf['log']}"
	assert leaf["completion"]["output"] == (last if lines == 50 else [note, *last])
	assert (note in _text(result)) is (lines == 51)


async def test_camas_command_refusals_are_tool_errors(tmp_path: Path) -> None:
	session = _session({"seq": Command(Task("a") + Task("b"))}, tmp_path)
	cases = (
		({"name": "sqe"}, "no command named 'sqe'; did you mean 'seq'?"),
		({"name": "seq", "input": "y"}, "input applies to a single-leaf or Pipe command"),
		({"name": "seq", "args": ["-v"]}, "only apply to Task"),
		({"name": "seq", "bogus": 1}, "invalid camas_command arguments"),
	)
	for arguments, message in cases:
		result = await serve.call(session, "camas_command", arguments)
		assert result.isError is True
		assert message in _text(result)


async def test_camas_command_reports_a_load_error(tmp_path: Path) -> None:
	session = Session(LoadErr(tmp_path / "tasks.py", RuntimeError("boom")), tmp_path, Compat())
	result = await serve.call(session, "camas_command", {"name": "x"})
	assert result.isError is True
	assert serve.command_names(session.project) == ()


async def test_camas_run_points_a_command_name_to_camas_command(tmp_path: Path) -> None:
	session = _session(
		{"flash": Command("x"), "flash_board": Command("y")}, tmp_path, tasks={"lint": Task("ruff")}
	)
	result = await serve.run_call(session, {"task": "flash"})
	assert result.isError is True
	assert "'flash' is a Command: run it with camas_command" in _text(result)
	hyphenated = await serve.run_call(session, {"task": "flash-board"})
	assert "'flash_board' is a Command: run it with camas_command" in _text(hyphenated)


def test_camas_list_reports_commands_apart_from_tasks(tmp_path: Path) -> None:
	session = _session(
		{
			"flash": Command("probe-rs run", help="Flash the board"),
			"quiet": Command("probe-rs reset", help=""),
		},
		tmp_path,
		tasks={"lint": Task("ruff check .")},
	)
	result = serve.list_call(session, {})
	text = _text(result)
	assert "Commands (side-effectful; run with camas_command, never camas_run):" in text
	assert "  flash  Flash the board" in text
	assert "probe-rs reset" not in text
	assert "Commands" not in _text(serve.list_call(_session({}, tmp_path), {}))


def test_camas_check_warns_on_command_placeholders_and_resolves_camas_command() -> None:
	state = LoadOk(
		tasks={"ship": Task("camas flash")},
		source=None,
		scope_effects={},
		commands={"flash": Command("probe-rs run --chip {CHIP}")},
	)
	assert to_check_response(state).warnings == (
		"command 'flash' runs {CHIP} literally: declare it in params= to fill it",
	)


def test_camas_check_counts_the_commands_a_project_loads(tmp_path: Path) -> None:
	state = LoadOk(
		tasks={},
		source=tmp_path / "pyproject.toml",
		scope_effects={},
		commands={"deploy": Command("deploy-tool")},
	)
	resp = to_check_response(state)
	assert (resp.task_count, resp.command_count) == (0, 1)
	assert "loads (0 task(s), 1 command(s); no type checker ran)" in serve.check_text(resp)


def test_camas_command_tool_lists_command_names_and_is_destructive() -> None:
	tool = serve.tools((), Compat(emit_structured=True), ("flash",)).command
	assert tool.name == "camas_command"
	assert tool.inputSchema["properties"]["name"]["enum"] == ["flash"]
	assert tool.annotations is not None
	assert tool.annotations.destructiveHint is True


PRINT_ARGS = Task(
	("python", "-c", "import sys; print(len(sys.argv) - 1, *sys.argv[1:], sep='|')", "{version}")
)


def _params_session(base: Path) -> Session:
	flash = Command(
		"python -c \"import sys; print(len(sys.argv) - 1, *sys.argv[1:], sep='|')\" {chip} {count}",
		params={"chip": Param(str, "nrf52840", help="the chip"), "count": Param(int, 1)},
	)
	release = Command(PRINT_ARGS, params={"version": Param(str)})
	return _session({"flash": flash, "release": release}, base, config=Config(leaf_color=False))


async def test_camas_command_fills_params(tmp_path: Path) -> None:
	session = _params_session(tmp_path)
	cases = (
		({"name": "flash"}, "2|nrf52840|1"),
		({"name": "flash", "params": {"chip": "a b", "count": "5"}}, "2|a b|5"),
		({"name": "flash", "params": {"chip": "it's", "count": 7}}, "2|it's|7"),
		({"name": "release", "params": {"version": "0.1.31"}, "args": ["-q"]}, "2|0.1.31|-q"),
	)
	for arguments, line in cases:
		result = await serve.call(session, "camas_command", arguments)
		assert result.isError is False, _text(result)
		assert line in _text(result)


async def test_camas_command_param_refusals_name_the_param(tmp_path: Path) -> None:
	session = _params_session(tmp_path)
	cases = (
		({"name": "release"}, "release requires param 'version'"),
		(
			{"name": "flash", "params": {"chp": "x"}},
			"flash has no param 'chp'; did you mean 'chip'?",
		),
		({"name": "flash", "params": {"count": "abc"}}, "param 'count' expects an int, got 'abc'"),
		({"name": "flash", "params": {"count": 1.5}}, "param 'count' expects an int, got 1.5"),
		({"name": "flash", "params": {"chip": 5}}, "param 'chip' expects a str, got 5"),
		({"name": "flash", "params": {"count": True}}, "params.count"),
		({"name": "flash", "params": {"chip": True}}, "params.chip"),
	)
	for arguments, message in cases:
		result = await serve.call(session, "camas_command", arguments)
		assert result.isError is True
		assert message in _text(result)


def test_camas_list_reports_command_params(tmp_path: Path) -> None:
	session = _params_session(tmp_path)
	assert isinstance(session.project, LoadOk)
	listed = to_list_response({}, None, {}, expand=False, commands=session.project.commands)
	assert [info.model_dump() for info in listed.commands[0].params] == [
		{
			"name": "chip",
			"type": "str",
			"required": False,
			"default": "nrf52840",
			"help": "the chip",
		},
		{"name": "count", "type": "int", "required": False, "default": 1, "help": None},
	]
	text = _text(serve.list_call(session, {}))
	assert "  (params: chip: str = 'nrf52840'; count: int = 1)" in text
	assert "(params: version: str, required)" in text
