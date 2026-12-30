# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

"""What an answer tells the agent in its text is in its structured part too."""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any, Final

import pytest
from mcp import types

from camas import Claude, Command, Config, Parallel, Task
from camas.main.state import LoadOk
from camas.mcp import serve
from camas.mcp.forward import stale_notice, tool_error, with_notice
from camas.mcp.limit import ANSWER_CHARS, json_chars
from camas.mcp.serve import Compat, Session

if TYPE_CHECKING:
	from collections.abc import Mapping
	from pathlib import Path

	from camas.v0.task import TaskNode

OK: Final = Task((sys.executable, "-Sc", "pass"), name="ok")
BAD: Final = Task((sys.executable, "-Sc", "raise SystemExit(1)"), name="bad")
SCOPED: Final = Task("true {paths}", name="scoped", paths="src")
UNFILLED: Final = Parallel(Task("echo {V}"), matrix={"V": ()}, name="unfilled")
VERSIONS: Final = Parallel(Task("echo {V}"), matrix={"V": ("1", "2")}, name="versions")
NOISY: Final = Parallel(
	*(
		Task((sys.executable, "-Sc", "print('x' * 9000); raise SystemExit(1)"), name=f"noisy-{i}")
		for i in range(12)
	),
	name="noisy",
)
TASKS: Final[Mapping[str, TaskNode]] = {
	"ok": OK,
	"bad": BAD,
	"scoped": SCOPED,
	"unfilled": UNFILLED,
	"versions": VERSIONS,
	"noisy": NOISY,
}
UNCOVERED: Final = {"task": "scoped", "paths": ["d.md"]}
NOTHING_COVERED: Final = "No task leaf covers d.md — nothing to run."


def _session(base: Path, *, pin: str = "") -> Session:
	(base / "d.md").touch()
	source = base / "tasks.py"
	source.write_text(f'# /// script\n# dependencies = ["camas{pin}"]\n# ///\n' if pin else "")
	commands = {"ship": Command(OK.cmd)}
	return Session(
		LoadOk(TASKS, source, {}, Config(default_task=OK, github_task=OK), commands=commands),
		base,
		Compat(),
	)


def _text(result: types.CallToolResult) -> str:
	return "\n".join(block.text for block in result.content if isinstance(block, types.TextContent))


def _warnings(result: types.CallToolResult) -> list[str]:
	assert result.structuredContent is not None
	warnings: list[str] = result.structuredContent["warnings"]
	return warnings


@pytest.mark.parametrize(
	("tool", "arguments", "expected"),
	[
		("camas_run", {"task": "bad"}, "Tip: a failing leaf has no agent_format"),
		("camas_run", {"task": "bad", "under": 60}, "Tip: a failing leaf has no agent_format"),
		("camas_gate", {"task": "bad"}, "Tip: a failing leaf has no agent_format"),
		("camas_run", UNCOVERED, NOTHING_COVERED),
		("camas_run", {**UNCOVERED, "under": 60}, NOTHING_COVERED),
		("camas_fix", {}, "camas_fix: nothing to fix — no fix node registered"),
		("camas_fix", UNCOVERED, "camas_fix: nothing to fix — no fix leaf covers the paths."),
		("camas_fix", {"task": "unfilled"}, "camas_fix: nothing to fix — matrix axis 'V'"),
	],
)
async def test_a_hint_is_in_the_text_and_in_the_warnings(
	tmp_path: Path, tool: str, arguments: dict[str, Any], expected: str
) -> None:
	result = await serve.call(_session(tmp_path), tool, arguments)
	(warning,) = _warnings(result)
	assert warning.startswith(expected)
	assert _text(result).endswith(warning)


@pytest.mark.parametrize(
	("tool", "arguments", "remedy"),
	[
		("camas_run", {"task": "unfilled"}, 'supply matrix_overrides={"V": ["VALUE"]}'),
		(
			"camas_run",
			{"task": "unfilled", "under": 5.0},
			'supply matrix_overrides={"V": ["VALUE"]}',
		),
		("camas_gate", {"task": "unfilled"}, "give it a value in tasks.py"),
		("camas_gate", {"task": "ok"}, "give it a value in tasks.py"),
		("camas_fix", {}, "give it a value in tasks.py"),
	],
)
async def test_an_axis_without_a_value_is_answered_with_what_the_tool_takes(
	tmp_path: Path, tool: str, arguments: dict[str, Any], remedy: str
) -> None:
	config = Config(agent=Claude(fix=UNFILLED))
	session = Session(LoadOk(TASKS, tmp_path / "tasks.py", {}, config), tmp_path, Compat())
	text = _text(await serve.call(session, tool, arguments))
	assert f"matrix axis 'V' is required but unset — {remedy}" in text
	assert ("matrix_overrides" in text) is (tool == "camas_run")


@pytest.mark.parametrize("arguments", [{}, {"under": 60}, {"as_github": True}])
async def test_a_run_without_a_task_names_the_one_it_picked(
	tmp_path: Path, arguments: dict[str, Any]
) -> None:
	result = await serve.call(_session(tmp_path), "camas_run", arguments)
	(warning,) = _warnings(result)
	assert warning == "No `task` was given, so this ran 'ok'."
	assert _text(result).endswith(warning)


async def test_a_run_without_a_task_that_fails_has_both_warnings(tmp_path: Path) -> None:
	session = Session(
		LoadOk({"bad": BAD}, tmp_path / "tasks.py", {}, Config(default_task=BAD)),
		tmp_path,
		Compat(),
	)
	picked, tip = _warnings(await serve.call(session, "camas_run", {}))
	assert "'bad'" in picked
	assert tip.startswith("Tip: ")


CALLS: Final[tuple[tuple[str, dict[str, Any]], ...]] = (
	("camas_list", {}),
	("camas_run", {"task": "ok"}),
	("camas_run", {"task": "ok", "dry_run": True}),
	("camas_check", {}),
	("camas_docs", {}),
	("camas_gate", {"task": "ok"}),
	("camas_fix", {"task": "ok"}),
	("camas_init", {}),
	("camas_github_matrix", {"task": "versions"}),
	("camas_command", {"name": "ship"}),
)


@pytest.mark.parametrize(("tool", "arguments"), CALLS)
async def test_every_tool_warns_of_a_version_that_the_pin_excludes(
	tmp_path: Path, tool: str, arguments: dict[str, Any]
) -> None:
	result = await serve.call(_session(tmp_path, pin="==999.0.0"), tool, arguments)
	warning, *_ = _warnings(result)
	assert "does not satisfy tasks.py pin ==999.0.0" in warning
	assert _text(result).startswith(f"{warning}\n\n")


@pytest.mark.parametrize(("tool", "arguments"), CALLS)
async def test_an_answer_with_nothing_to_warn_of_has_an_empty_list(
	tmp_path: Path, tool: str, arguments: dict[str, Any]
) -> None:
	assert _warnings(await serve.call(_session(tmp_path), tool, arguments)) == []


def test_a_notice_reaches_the_answer_of_a_camas_that_has_no_warnings() -> None:
	older = types.CallToolResult(content=[], structuredContent={"returncode": 0})
	assert with_notice(older, "a notice").structuredContent == {
		"returncode": 0,
		"warnings": ["a notice"],
	}


def test_a_notice_leaves_an_error_without_a_structured_part() -> None:
	noticed = with_notice(tool_error("boom"), "a notice")
	assert (_text(noticed), noticed.structuredContent) == ("boom\na notice", None)


@pytest.mark.parametrize("tool", ["camas_run", "camas_gate"])
async def test_the_limit_of_an_answer_holds_with_every_warning(tmp_path: Path, tool: str) -> None:
	session = _session(tmp_path, pin="==999.0.0")
	result = with_notice(
		with_notice(
			await serve.call(session, tool, {"task": "noisy"}), stale_notice("SyntaxError: x")
		),
		f"Checkout: {tmp_path}",
	)
	assert len(_warnings(result)) == 4
	links = sum(
		len(f"[Resource link: {block.name}] {block.uri} ({block.description})\n")
		for block in result.content
		if isinstance(block, types.ResourceLink)
	)
	assert ANSWER_CHARS * 0.8 < json_chars(result.structuredContent) + links <= ANSWER_CHARS
