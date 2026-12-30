# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from mcp import types

from camas import AgentFormat, Config, Parallel, Pipe, Task
from camas.core.completion import RunResult, TaskResult
from camas.main.state import LoadOk
from camas.mcp import serve
from camas.mcp.serve import Compat, Session
from camas.mcp.tip import agent_format_tip
from camas.v0.completion import Finished, Stopped

if TYPE_CHECKING:
	from pathlib import Path

	from camas.v0.task import OutputKind

FORMATLESS_TRUNCATED_FAILURE = Task(
	("python", "-c", "[print(i) for i in range(60)]; raise SystemExit(1)"), name="bad"
)
TRUNCATED_PASS = Task(("python", "-c", "[print(i) for i in range(60)]"), name="many")


def _session(base: Path) -> Session:
	state = LoadOk(
		tasks={"bad": FORMATLESS_TRUNCATED_FAILURE, "many": TRUNCATED_PASS},
		source=base / "tasks.py",
		scope_effects={},
		config=None,
	)
	return Session(state, base, Compat(emit_structured=False))


def _text(result: types.CallToolResult) -> str:
	return "\n".join(block.text for block in result.content if isinstance(block, types.TextContent))


@pytest.mark.parametrize("budget", [{}, {"under": 60.0}])
async def test_camas_run_tells_of_a_formatless_truncated_failure(
	tmp_path: Path, budget: dict[str, float]
) -> None:
	text = _text(await serve.run_call(_session(tmp_path), {"task": "bad", **budget}))
	assert "Tip: output was truncated" in text
	assert "a failing leaf has no agent_format, so its output is unstructured raw text" in text


async def test_camas_run_gives_no_tip_for_a_pass(tmp_path: Path) -> None:
	arguments = {"task": "many", "verbosity": "full"}
	assert "Tip:" not in _text(await serve.run_call(_session(tmp_path), arguments))


@pytest.mark.parametrize("kind", ["junit", "rdjson"])
async def test_a_tool_that_crashed_before_its_report_gets_no_tip(
	tmp_path: Path, kind: OutputKind
) -> None:
	crash = Task(
		("python", "-c", "[print(i) for i in range(80)]; raise SystemExit(1)"),
		name="crash",
		agent_format=AgentFormat("{report}", kind),
	)
	session = Session(
		LoadOk({"crash": crash}, tmp_path / "tasks.py", {}, Config(default_task=crash)),
		tmp_path,
		Compat(),
	)
	for tool in ("camas_run", "camas_gate"):
		text = _text(await serve.call(session, tool, {}))
		assert "earlier output truncated" in text or "… truncated" in text
		assert "Tip:" not in text


@pytest.mark.parametrize(("count", "limit", "expected"), [(12, 8000, False), (12, 2000, True)])
async def test_the_tip_goes_by_the_limits_of_a_task_not_that_of_the_answer(
	tmp_path: Path, count: int, limit: int, expected: bool
) -> None:
	report = '{"runs": [{"results": [' + ",".join(['{"ruleId": "E1"}'] * 300) + "]}]}"
	node = Parallel(
		*(
			Task(
				("python", "-c", f"print('{report}'); raise SystemExit(1)"),
				name=f"check-{i}",
				agent_format=AgentFormat("", "sarif", limit),
			)
			for i in range(count)
		)
	)
	session = Session(
		LoadOk({"check": node}, tmp_path / "tasks.py", {}, Config(default_task=node)),
		tmp_path,
		Compat(),
	)
	result = await serve.call(session, "camas_run", {"task": "check"})
	assert result.structuredContent is not None
	assert result.structuredContent["truncated"] is True
	assert ("Tip:" in _text(result)) is expected


PERHAPS_MEMORY = "perhaps because memory ran out. If so, a lower `jobs` may help parallel tasks."
KILLED = f"Exit -9: SIGKILL ended a task, {PERHAPS_MEMORY}"
EXIT_137 = f"Exit 137 usually means that SIGKILL ended a task, {PERHAPS_MEMORY}"


@pytest.mark.parametrize(
	("code", "other", "expected", "tip"),
	[
		(-9, 0, (KILLED,), False),
		(137, 0, (EXIT_137,), False),
		(137, 1, (EXIT_137,), True),
		(9, 0, (), True),
	],
)
def test_a_killed_task_is_told_from_one_without_an_agent_format(
	code: int, other: int, expected: tuple[str, ...], tip: bool
) -> None:
	node = Parallel(Task("a", name="killed"), Task("b", name="other"))
	leaves = (
		TaskResult("killed", Finished(code, 0.1, ())),
		TaskResult("other", Finished(other, 0.1, ())),
	)
	hints = agent_format_tip(node, RunResult(1, leaves, 0.1), (), None)
	assert hints[: len(expected)] == expected
	assert [hint.startswith("Tip: a failing leaf") for hint in hints[len(expected) :]] == [
		True
	] * tip


@pytest.mark.parametrize(
	("completion", "expected"), [(Finished(-9, 0.1, ()), (KILLED,)), (Stopped(-9, 0.1, ()), ())]
)
def test_tasks_killed_together_share_one_hint_and_stopped_ones_have_none(
	completion: Finished | Stopped, expected: tuple[str, ...]
) -> None:
	node = Parallel(*(Task("t", name=name) for name in "ab"))
	result = RunResult(1, tuple(TaskResult(name, completion) for name in "ab"), 0.1)
	assert agent_format_tip(node, result, (), None) == expected


def test_a_pipe_whose_first_stage_was_killed_gets_only_the_hint() -> None:
	leaves = (TaskResult("a", Finished(-9, 0.1, ())), TaskResult("b", Finished(0, 0.1, ())))
	assert agent_format_tip(Pipe("a", "b"), RunResult(-9, leaves, 0.1), (), None) == (KILLED,)


@pytest.mark.parametrize("tool", ["camas_run", "camas_gate"])
async def test_a_killed_task_is_explained_in_the_answer(tmp_path: Path, tool: str) -> None:
	script = "[print(i) for i in range(60)]; raise SystemExit(137)"
	killed = Task(("python", "-c", script), name="killed")
	state = LoadOk(tasks={"killed": killed}, source=tmp_path / "tasks.py", scope_effects={})
	result = await serve.call(Session(state, tmp_path, Compat()), tool, {"task": "killed"})
	assert result.structuredContent is not None
	assert result.structuredContent["warnings"] == [EXIT_137]
	assert EXIT_137 in _text(result)
