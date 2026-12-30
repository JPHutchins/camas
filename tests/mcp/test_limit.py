# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
from hypothesis import given
from hypothesis import strategies as st
from mcp import types

from camas import AgentFormat, Claude, Command, Config, Parallel, Pipe, Task
from camas.core.completion import RunResult, TaskResult
from camas.main.state import LoadOk
from camas.mcp import serve, wire
from camas.mcp.envelope import agent_envelopes
from camas.mcp.limit import (
	ALL_FINDINGS_CHARS,
	ANSWER_CHARS,
	FINDING_CHARS,
	common_length,
	json_chars,
	link_chars,
)
from camas.mcp.result import to_run_response
from camas.mcp.serve import Compat, Session
from camas.v0.completion import Finished

if TYPE_CHECKING:
	from camas.v0.task import OutputKind

LOGS = Path("/logs").absolute()
FINDING = "src/a.py:1:1: error: something is wrong here"


def _sarif(findings: int) -> str:
	return json.dumps(
		{
			"runs": [
				{
					"results": [
						{"ruleId": f"E{i}", "message": {"text": "something is wrong here"}}
						for i in range(findings)
					]
				}
			]
		}
	)


def _junit(findings: int) -> str:
	cases = "".join(
		f'<testcase name="E{i}"><failure message="something is wrong here"/></testcase>'
		for i in range(findings)
	)
	return f"<testsuite>{cases}</testsuite>"


def _failed(outputs: tuple[str, ...], passing: int = 0) -> RunResult:
	return RunResult(
		1,
		(
			*(
				TaskResult(
					f"check-{i}",
					Finished(1, 0.1, tuple(f"{x}\n".encode() for x in out.split("\n"))),
				)
				for i, out in enumerate(outputs)
			),
			*(TaskResult(f"pass-{i}", Finished(0, 0.1, ())) for i in range(passing)),
		),
		0.1,
	)


def _node(failing: int, passing: int = 0, kind: OutputKind | None = None) -> Parallel:
	fmt = AgentFormat("--json", kind) if kind is not None else None
	return Parallel(
		*(Task("check", name=f"check-{i}", agent_format=fmt) for i in range(failing)),
		*(Task("true", name=f"pass-{i}") for i in range(passing)),
	)


def _run(
	outputs: tuple[str, ...], *, passing: int = 0, kind: OutputKind | None = None
) -> tuple[wire.RunResponse, tuple[types.ResourceLink, ...]]:
	result = _failed(outputs, passing)
	logs = (
		*(LOGS / f"{i:03}_check-{i}.log" for i in range(len(outputs))),
		*(None for _ in range(passing)),
	)
	resp = to_run_response(_node(len(outputs), passing, kind), result, logs=logs)
	return resp, serve.log_links(resp, logs)


def _shown(resp: wire.RunResponse, links: tuple[types.ResourceLink, ...]) -> int:
	return json_chars(resp.model_dump(mode="json")) + sum(
		len(f"[Resource link: {link.name}] {link.uri} ({link.description})\n") for link in links
	)


def _payloads(resp: wire.RunResponse) -> list[str]:
	return [envelope.payload for envelope in resp.diagnostics or ()]


@given(st.lists(st.integers(0, 500), max_size=12).map(tuple), st.integers(0, 3000))
def test_common_length_fills_the_room_and_no_more(lengths: tuple[int, ...], room: int) -> None:
	longest = common_length(lengths, room)
	if longest is None:
		assert sum(lengths) <= room
	else:
		assert sum(min(length, longest) for length in lengths) <= room
		assert sum(min(length, longest + 1) for length in lengths) > room


@pytest.mark.parametrize("failing", [12, 40])
@pytest.mark.parametrize(
	("output", "kind"),
	[
		("\n".join(f"{i} {FINDING}" for i in range(200)), None),
		("\n".join(f'{i} C:\\src\\"a".py' * 5 for i in range(500)), None),
		(_sarif(60), "sarif"),
		(_sarif(600), "sarif"),
		('{"message": "something"}\n' * 200, "rdjson"),
	],
	ids=["plain", "escapes", "sarif", "sarif over its own limit", "rdjson"],
)
def test_the_answer_to_many_failures_fits_and_names_each(
	failing: int, output: str, kind: OutputKind | None
) -> None:
	resp, links = _run((output,) * failing, kind=kind)
	assert ANSWER_CHARS * 0.8 < _shown(resp, links) <= ANSWER_CHARS
	assert resp.truncated is True
	assert resp.diagnostics is not None
	assert [(e.name, e.log) for e in resp.diagnostics] == [
		(f"check-{i}", str(LOGS / f"{i:03}_check-{i}.log")) for i in range(failing)
	]
	assert all(e.truncated and e.output_kind == "raw" for e in resp.diagnostics)
	assert all(json_chars(e.payload) >= FINDING_CHARS * 0.8 for e in resp.diagnostics)


def test_the_longest_findings_are_cut_and_short_ones_stay_whole() -> None:
	long = "\n".join(f"{i} {'x' * 500}" for i in range(50))
	resp, _ = _run((FINDING, long, FINDING, long))
	assert resp.diagnostics is not None
	assert [e.truncated for e in resp.diagnostics] == [False, True, False, True]
	assert _payloads(resp)[0] == _payloads(resp)[2] == FINDING


def test_an_answer_within_the_limit_is_left_alone() -> None:
	output = "\n".join([FINDING] * 50)
	resp, _ = _run((output,) * 3)
	assert _payloads(resp) == [output] * 3
	assert resp.truncated is False


def test_plain_output_keeps_its_end_and_a_report_its_first_findings() -> None:
	plain, _ = _run(("\n".join(f"{i} {FINDING}" for i in range(50)),) * 40)
	assert all(payload.endswith(f"49 {FINDING}") for payload in _payloads(plain))
	reports: tuple[tuple[str, OutputKind], ...] = (
		(_sarif(60), "sarif"),
		(_sarif(600), "sarif"),
		(_junit(60), "junit"),
		(_junit(600), "junit"),
	)
	for report, kind in reports:
		listed, _ = _run((report,) * 40, kind=kind)
		for payload in _payloads(listed):
			headline, first, *_, last = payload.splitlines()
			assert headline.startswith(f"{report.count('something')} ")
			assert first.startswith("E0")
			assert last.endswith("more not listed")
	unread, _ = _run(('{"first": 1}' + "\n{}" * 1000,) * 40, kind="rdjson")
	assert all(payload.startswith('{"first": 1}') for payload in _payloads(unread))


def test_output_beside_a_report_is_cut_too_and_says_where_the_rest_is() -> None:
	around = "\n".join(f"{i} {'warning ' * 20}" for i in range(600))
	resp, links = _run((f"{around}\n{_sarif(1)}",) * 12, kind="sarif")
	assert _shown(resp, links) <= ANSWER_CHARS
	assert resp.truncated is True
	assert resp.diagnostics is not None
	for envelope in resp.diagnostics:
		assert (envelope.output_kind, envelope.payload) == ("sarif", _sarif(1))
		assert envelope.output is not None
		note, *kept = envelope.output.splitlines()
		assert note.endswith(f"full output: {envelope.log}")
		assert kept[-1].startswith("599 warning")


@pytest.mark.parametrize(
	("failing", "passing", "expected"),
	[(1, 200, ALL_FINDINGS_CHARS), (200, 0, FINDING_CHARS * 200)],
	ids=["one failure among many passing tasks", "very many failures"],
)
def test_findings_keep_some_room_whatever_else_is_in_the_answer(
	failing: int, passing: int, expected: int
) -> None:
	resp, links = _run(("\n".join([FINDING * 5] * 50),) * failing, passing=passing)
	assert _shown(resp, links) > ANSWER_CHARS
	assert expected * 0.95 < sum(map(json_chars, _payloads(resp))) <= expected


@pytest.mark.parametrize("kind", ["sarif", "rdjson"])
def test_a_failed_earlier_stage_of_a_pipe_keeps_the_end_of_its_stderr(kind: OutputKind) -> None:
	node = Pipe(Task("tool", name="tool", agent_format=AgentFormat("--json", kind)), "convert")
	(tool,) = _failed((f"{_sarif(1)}\n{'warning ' * 90}\nthe end",)).results
	result = RunResult(1, (tool, TaskResult("convert", Finished(0, 0.1, ()))), 0.1)
	whole, cut = (agent_envelopes(node, result, longest=longest)[1] for longest in (None, 200))
	assert (whole.output_kind, whole.truncated) == ("raw", False)
	assert (cut.output_kind, cut.truncated) == ("raw", True)
	assert whole.payload.endswith(cut.payload)
	assert 190 < json_chars(cut.payload) <= 200


def test_a_list_that_is_just_too_long_is_cut() -> None:
	node = _node(1, kind="sarif")
	(whole,) = agent_envelopes(node, _failed((_sarif(300),)))
	listed = json_chars(whole.payload)
	for longest in (listed - 1, listed - 2):
		(cut,) = agent_envelopes(node, _failed((_sarif(300),)), longest=longest)
		assert listed - 100 < json_chars(cut.payload) <= longest


def test_a_report_whose_list_is_far_shorter_and_just_too_long_is_cut() -> None:
	report = json.dumps(
		{"runs": [{"results": [{"ruleId": "E" * 40, "properties": "y" * 150}] * 30}]}
	)
	listed = json_chars("\n".join(["30 findings", *["E" * 40] * 30]))
	(cut,) = agent_envelopes(_node(1, kind="sarif"), _failed((report,)), longest=listed - 1)
	assert cut.payload.endswith("more not listed")
	assert listed - 100 < json_chars(cut.payload) < listed


def test_a_raw_report_over_its_own_limit_keeps_its_end(tmp_path: Path) -> None:
	report = tmp_path / "r.report"
	report.write_text("line\n" * 5000 + "FINAL ERROR")
	node = Task("check", agent_format=AgentFormat("--out {report}", "raw"))
	(whole,), (cut,) = (
		agent_envelopes(node, _failed(("",)), (report,), longest=longest) for longest in (None, 60)
	)
	assert str(report) in whole.payload
	assert cut.payload.endswith("line\nFINAL ERROR")


def test_a_raw_report_shorter_than_the_pointer_to_it_stays_whole(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	monkeypatch.chdir(tmp_path)
	report = Path("r.report")
	report.write_text("x" * 100)
	node = Task("check", agent_format=AgentFormat("--out {report}", "raw", limit=90))
	(cut,) = agent_envelopes(node, _failed(("",)), (report,), longest=101)
	assert cut.payload == "x" * 100


def test_a_blank_raw_report_leaves_the_plain_output_in_a_cut(tmp_path: Path) -> None:
	report = tmp_path / "r.report"
	report.write_text("\n")
	node = Task("check", agent_format=AgentFormat("--out {report}", "raw"))
	(cut,) = agent_envelopes(node, _failed((f"{FINDING}\n" * 20 + "end",)), (report,), longest=60)
	assert cut.payload.endswith("\nend")


def test_an_output_shorter_than_the_note_about_a_cut_stays() -> None:
	node, result = _node(1, kind="sarif"), _failed((f"a short warning\n{_sarif(1)}",))
	(envelope,) = agent_envelopes(node, result, longest=5)
	assert envelope.output == "a short warning"


def test_a_cut_leaves_out_an_output_that_its_note_fills() -> None:
	output = "\n".join(f"{i} warning" for i in range(600))
	node, result = _node(1, kind="sarif"), _failed((f"{output}\n{_sarif(1)}",))
	(envelope,) = agent_envelopes(node, result, longest=5)
	assert envelope.output == "… earlier output truncated\n"


def test_link_chars_measures_the_link_that_the_answer_has() -> None:
	resp, links = _run((FINDING,))
	(link,) = links
	assert link_chars(resp.leaves[0].name, str(LOGS / "000_check-0.log")) == len(
		f"[Resource link: {link.name}] {link.uri} ({link.description})\n"
	)


NOISY = Parallel(
	*(
		Task(
			(sys.executable, "-Sc", f"print('{FINDING * 3}\\n' * 200); raise SystemExit(1)"),
			name=f"check-{i}",
		)
		for i in range(12)
	),
	name="check",
)


def _session(base: Path) -> Session:
	return Session(
		LoadOk(
			{"check": NOISY},
			base / "tasks.py",
			{},
			Config(agent=Claude(fix=NOISY, check=NOISY)),
			commands={
				"ship": Command(
					(sys.executable, "-Sc", f"print('{'y' * 900}\\n' * 60); raise SystemExit(1)")
				)
			},
		),
		base,
		Compat(),
	)


def _answer(result: types.CallToolResult) -> int:
	assert result.structuredContent is not None
	return json_chars(result.structuredContent) + sum(
		len(f"[Resource link: {block.name}] {block.uri} ({block.description})\n")
		for block in result.content
		if isinstance(block, types.ResourceLink)
	)


@pytest.mark.parametrize(
	("tool", "arguments"),
	[
		("camas_run", {"task": "check"}),
		("camas_run", {"task": "check", "under": 60.0}),
		("camas_fix", {}),
		("camas_gate", {}),
		("camas_command", {"name": "ship"}),
	],
)
async def test_every_tool_that_reports_failures_has_the_limit(
	tmp_path: Path, tool: str, arguments: dict[str, Any]
) -> None:
	result = await serve.call(_session(tmp_path), tool, arguments)
	assert result.structuredContent is not None
	assert any(e["truncated"] for e in result.structuredContent["diagnostics"])
	assert ANSWER_CHARS * 0.8 < _answer(result) <= ANSWER_CHARS


@pytest.mark.parametrize(("passing", "inline"), [(1, True), (8, False)])
async def test_camas_command_leaves_out_passing_output_before_it_cuts_a_failure(
	tmp_path: Path, passing: int, inline: bool
) -> None:
	line = "y" * 119
	steps = (
		*(f"print('{line}\\n' * 60)" for _ in range(passing)),
		f"print('{line}\\n' * 48); raise SystemExit(1)",
	)
	command = Command(*((sys.executable, "-Sc", step) for step in steps))
	session = Session(
		LoadOk({}, tmp_path / "tasks.py", {}, commands={"ship": command}), tmp_path, Compat()
	)
	result = await serve.call(session, "camas_command", {"name": "ship"})
	assert result.structuredContent is not None
	assert _answer(result) <= ANSWER_CHARS
	(failure,) = result.structuredContent["diagnostics"]
	assert len(failure["payload"]) >= 47 * 120
	leaves = result.structuredContent["leaves"][:-1]
	assert result.structuredContent["truncated"] is not inline
	assert all(bool(leaf["completion"]["output"]) is inline and leaf["log"] for leaf in leaves)


@pytest.mark.parametrize(
	("steps", "lines", "width", "kept"),
	[(4, 48, 317, 16), (1, 50, 900, 24), (1, 1, 60_000, 0), (4, 48, 20, 48)],
	ids=["long lines", "one step", "one huge line", "an answer that fits"],
)
async def test_a_passing_camas_command_keeps_the_last_lines_that_fit(
	tmp_path: Path, steps: int, lines: int, width: int, kept: int
) -> None:
	script = f"import sys; sys.stdout.write(''.join(f'{{i:0{width}}}\\n' for i in range({lines})))"
	command = Command(*((sys.executable, "-Sc", script) for _ in range(steps)))
	session = Session(
		LoadOk({}, tmp_path / "tasks.py", {}, commands={"ship": command}), tmp_path, Compat()
	)
	result = await serve.call(session, "camas_command", {"name": "ship"})
	assert result.structuredContent is not None
	assert _answer(result) <= ANSWER_CHARS
	assert result.structuredContent["truncated"] is (kept < lines)
	last = [f"{i:0{width}}" for i in range(lines - kept, lines)]
	for leaf in result.structuredContent["leaves"]:
		note = f"… earlier output truncated; full output: {leaf['log']}"
		assert leaf["completion"]["output"] == ([note, *last] if kept < lines else last)


async def test_one_long_line_leaves_the_output_of_the_other_steps(tmp_path: Path) -> None:
	scripts = ("print('x' * 28_000)", "print('a', 'b', 'c', sep=chr(10))")
	command = Command(*((sys.executable, "-Sc", script) for script in scripts))
	session = Session(
		LoadOk({}, tmp_path / "tasks.py", {}, commands={"ship": command}), tmp_path, Compat()
	)
	result = await serve.call(session, "camas_command", {"name": "ship"})
	assert result.structuredContent is not None
	assert _answer(result) <= ANSWER_CHARS
	long, short = result.structuredContent["leaves"]
	assert long["completion"]["output"] == [
		f"… earlier output truncated; full output: {long['log']}"
	]
	assert short["completion"]["output"] == ["a", "b", "c"]


def test_an_output_shorter_than_the_note_stays_whatever_the_answer_has() -> None:
	steps = 400
	node = Parallel(*(Task("true", name=f"step{i}") for i in range(steps)))
	done = TaskResult("step", Finished(0, 0.0, (b"done\n",)))
	resp = to_run_response(node, RunResult(0, (done,) * steps, 0.0), verbosity="full", full_tail=50)
	assert all(
		isinstance(leaf.completion, wire.Finished) and leaf.completion.output == ["done"]
		for leaf in resp.leaves
	)


def test_many_steps_with_many_short_lines_stay_under_the_limit() -> None:
	steps = 60
	node = Parallel(*(Task("true", name=f"step{i}") for i in range(steps)))
	done = TaskResult("step", Finished(0, 0.0, (b"line\n",) * 60))
	logs = tuple(Path("/logs") / f"{i:090}.log" for i in range(steps))
	resp = to_run_response(
		node, RunResult(0, (done,) * steps, 0.0), verbosity="full", full_tail=50, logs=logs
	)
	assert _shown(resp, ()) <= ANSWER_CHARS
	assert resp.truncated


async def test_camas_run_with_full_verbosity_has_no_limit(tmp_path: Path) -> None:
	result = await serve.call(
		_session(tmp_path), "camas_run", {"task": "check", "verbosity": "full"}
	)
	assert result.structuredContent is not None
	assert result.structuredContent["truncated"] is False
	assert _answer(result) > ANSWER_CHARS * 3
