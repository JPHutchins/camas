# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from mcp import types

from camas import AgentFormat, Config, Parallel, Task
from camas.main.state import LoadOk
from camas.mcp import serve
from camas.mcp.serve import Compat, Session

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
