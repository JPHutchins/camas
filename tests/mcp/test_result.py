# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from camas import AgentFormat, Parallel, Pipe, Sequential, Task
from camas.core.completion import RunResult, TaskResult
from camas.core.execution import run
from camas.core.gate import run_gate
from camas.main.state import LoadOk
from camas.mcp import wire
from camas.mcp.envelope import (
	agent_envelopes,
	has_failure_without_agent_format,
	has_truncation_agent_format_can_change,
	to_agent_envelope,
)
from camas.mcp.result import (
	to_check_response,
	to_gate_response,
	to_plan_response,
	to_run_response,
)
from camas.v0.completion import Errored, Finished, Skipped, Stopped

if TYPE_CHECKING:
	from camas.mcp.result import Verbosity
	from camas.v0.completion import Completion
	from camas.v0.task import OutputKind, TaskNode


SARIF = '{"runs": [{"results": [{"ruleId": "E1", "message": {"text": "unused"}}]}]}'
JUNIT = (
	'<testsuite><testcase classname="t" name="x"><failure message="boom"/></testcase></testsuite>'
)


async def _resp(node: TaskNode, *, verbosity: Verbosity = "failures") -> wire.RunResponse:
	return to_run_response(node, await run(node, interactive=False), verbosity=verbosity)


def test_to_plan_response_counts_the_leaves_and_shows_them_in_the_tree() -> None:
	node = Parallel(Task("a", name="a"), Task("b", name="b"), name="grp")
	resp = to_plan_response(node)
	assert (resp.returncode, resp.passed, resp.failed, resp.skipped, resp.planned) == (
		0,
		0,
		0,
		0,
		2,
	)
	assert (resp.leaves, resp.tree) == ((), "grp ∥\n┃ a\n┃ b")


def test_to_plan_response_keeps_a_command_with_line_breaks_on_one_line() -> None:
	node = Sequential("a", Task(("python", "-c", "x = 1\nprint(x)"), name="b"), name="grp")
	assert to_plan_response(node).tree == "grp →\n├─ a\n└─ b: python -c x = 1\\nprint(x)"


async def test_counts_and_blocked_by() -> None:
	node = Sequential(
		Task(("python", "-c", "raise SystemExit(1)"), name="fail"),
		Task(("python", "-c", "pass"), name="after"),
	)
	resp = await _resp(node)
	assert (resp.passed, resp.failed, resp.skipped) == (0, 1, 1)
	after = next(leaf for leaf in resp.leaves if leaf.name == "after").completion
	assert isinstance(after, wire.Skipped)
	assert after.blocked_by == "fail"


def _prints(name: str, lines: int, exit_code: int) -> Task:
	return Task(
		("python", "-c", f"[print(i) for i in range({lines})]; raise SystemExit({exit_code})"),
		name=name,
	)


@pytest.mark.parametrize(
	("verbosity", "failed_lines", "passed_lines"),
	[("summary", None, 0), ("failures", 50, 0), ("full", 80, 80)],
)
async def test_verbosity_decides_what_output_is_inline(
	verbosity: Verbosity, failed_lines: int | None, passed_lines: int
) -> None:
	node = Parallel(_prints("good", 80, 0), _prints("bad", 80, 1))
	resp = await _resp(node, verbosity=verbosity)
	good, bad = (leaf.completion for leaf in resp.leaves)
	assert isinstance(good, wire.Finished)
	assert isinstance(bad, wire.Finished)
	assert (len(good.output), bad.output) == (passed_lines, [])
	assert (
		None
		if resp.diagnostics is None
		else [(e.name, len(e.payload.splitlines())) for e in resp.diagnostics]
	) == (None if failed_lines is None else [("bad", failed_lines)])
	assert resp.truncated is (failed_lines == 50)


async def test_a_run_without_a_failure_has_no_diagnostics() -> None:
	assert (await _resp(_prints("good", 1, 0))).diagnostics == ()


async def test_str_command_preserved() -> None:
	resp = await _resp(Task("python --version", name="ver"), verbosity="summary")
	assert resp.leaves[0].command == "python --version"


def test_stopped_leaf_maps_to_wire_stopped() -> None:
	node = Task(("python", "-c", "pass"), name="t")
	result = RunResult(
		returncode=130,
		results=(TaskResult("t", Stopped(130, 0.5, (b"bye\n",))),),
		elapsed=0.5,
		interrupt_count=1,
	)
	resp = to_run_response(node, result, verbosity="full")
	comp = resp.leaves[0].completion
	assert isinstance(comp, wire.Stopped)
	assert comp.output == []
	assert resp.diagnostics is not None
	assert [envelope.payload for envelope in resp.diagnostics] == ["bye"]
	assert (resp.passed, resp.failed, resp.skipped, resp.interrupt_count) == (0, 1, 0, 1)


def test_errored_leaf_maps_to_wire_errored() -> None:
	node = Task(("does-not-exist-xyz",), name="ghost")
	result = RunResult(
		returncode=1,
		results=(
			TaskResult("ghost", Errored(127, "no such file or directory: does-not-exist-xyz")),
		),
		elapsed=0.01,
	)
	resp = to_run_response(node, result, verbosity="full")
	comp = resp.leaves[0].completion
	assert isinstance(comp, wire.Errored)
	assert comp.returncode == 127
	assert comp.message == "no such file or directory: does-not-exist-xyz"
	assert (resp.passed, resp.failed, resp.skipped) == (0, 1, 0)


def test_agent_envelope_finished_carries_verbatim_payload() -> None:
	task = Task(
		"ruff check .", name="lint", agent_format=AgentFormat("--output-format sarif", "sarif")
	)
	env = to_agent_envelope(task, TaskResult("lint", Finished(1, 0.1, (SARIF.encode(),))))
	assert (env.name, env.exit_code, env.output_kind) == ("lint", 1, "sarif")
	assert env.payload == SARIF
	assert env.output is None
	assert env.truncated is False


def test_agent_envelope_skipped_has_empty_payload() -> None:
	env = to_agent_envelope(Task("x", name="x"), TaskResult("x", Skipped(1, "dep")))
	assert env.exit_code == 1
	assert env.payload == ""


def test_agent_envelope_stopped_carries_partial_output() -> None:
	env = to_agent_envelope(
		Task("x", name="x"), TaskResult("x", Stopped(130, 0.1, (b"partial\n",)))
	)
	assert env.exit_code == 130
	assert env.payload == "partial"


def test_agent_envelope_errored_carries_message_as_payload() -> None:
	env = to_agent_envelope(
		Task("x", name="x"), TaskResult("x", Errored(127, "no such file or directory: x"))
	)
	assert env.exit_code == 127
	assert env.payload == "no such file or directory: x"


async def test_agent_envelopes_are_failures_only() -> None:
	node = Parallel(
		Task(("python", "-c", "pass"), name="ok"),
		Task(("python", "-c", "raise SystemExit(1)"), name="bad"),
	)
	envelopes = agent_envelopes(node, await run(node, interactive=False))
	assert tuple(e.name for e in envelopes) == ("bad",)


def test_agent_envelope_under_limit_passes_through() -> None:
	task = Task("lint", name="lint", agent_format=AgentFormat("--out sarif", "sarif", limit=100))
	env = to_agent_envelope(task, TaskResult("lint", Finished(1, 0.1, (b"short\n",))))
	assert env.payload == "short"
	assert env.truncated is False
	assert env.log is None


def _sarif_of(count: int) -> str:
	return json.dumps(
		{
			"runs": [
				{
					"results": [
						{"ruleId": f"E{i}", "message": {"text": "unused variable"}}
						for i in range(count)
					]
				}
			]
		},
		indent=2,
	)


def _printed(text: str) -> tuple[bytes, ...]:
	return tuple(line.encode() for line in text.splitlines(keepends=True))


@pytest.mark.parametrize("kind", ["rdjson", "lsp", "tap", "raw"])
def test_an_unread_report_file_comes_with_the_plain_output(
	kind: OutputKind, tmp_path: Path
) -> None:
	report_path, log = tmp_path / "t.report", tmp_path / "t.log"
	report_path.write_text("10 passed")
	task = Task("t", name="t", agent_format=AgentFormat("{report}", kind))
	result = TaskResult("t", Finished(1, 0.1, (b"coverage too low\n",)))
	env = to_agent_envelope(task, result, report_path=report_path, log=log)
	assert (env.output_kind, env.payload) == (kind, "10 passed")
	assert (env.output, env.log) == ("coverage too low", str(report_path))


def test_a_sarif_over_the_limit_is_listed_within_it(tmp_path: Path) -> None:
	task = Task("lint", name="lint", agent_format=AgentFormat("--out sarif", "sarif", limit=120))
	log = tmp_path / "lint.log"
	env = to_agent_envelope(
		task, TaskResult("lint", Finished(1, 0.1, _printed(_sarif_of(40)))), log=log
	)
	assert (env.output_kind, env.truncated, env.log, env.output) == ("raw", True, str(log), None)
	assert len(env.payload) <= 120
	first, *listed, last = env.payload.splitlines()
	assert first == "40 findings"
	assert listed == [f"E{i} unused variable" for i in range(len(listed))]
	assert last == f"{40 - len(listed)} more not listed"


def test_a_document_is_parted_from_the_text_around_it() -> None:
	task = Task("lint", name="lint", agent_format=AgentFormat("--out sarif", "sarif"))
	lines = (b"warning: bad noqa\n", f"{SARIF}\n".encode(), b"done\n")
	env = to_agent_envelope(task, TaskResult("lint", Finished(1, 0.1, lines)))
	assert (env.output_kind, env.payload) == ("sarif", SARIF)
	assert env.output is not None
	assert env.output.split() == ["warning:", "bad", "noqa", "done"]


@pytest.mark.parametrize("kind", ["sarif", "junit"])
def test_output_without_a_document_is_raw(kind: OutputKind) -> None:
	task = Task("lint", name="lint", agent_format=AgentFormat("--out", kind))
	env = to_agent_envelope(task, TaskResult("lint", Finished(2, 0.1, (b"error: bad config\n",))))
	assert (env.output_kind, env.payload) == ("raw", "error: bad config")


@pytest.mark.parametrize("kind", ["rdjson", "lsp", "tap"])
def test_a_kind_that_camas_does_not_read_is_verbatim_or_a_pointer(
	kind: OutputKind, tmp_path: Path
) -> None:
	result = TaskResult("lint", Finished(1, 0.1, (b"0123456789\n",)))
	log = tmp_path / "lint.log"

	def envelope(limit: int, log: Path | None) -> wire.AgentEnvelope:
		task = Task("lint", name="lint", agent_format=AgentFormat("--out", kind, limit))
		return to_agent_envelope(task, result, log=log)

	assert (envelope(10, log).output_kind, envelope(10, log).payload) == (kind, "0123456789")
	over = envelope(9, log)
	assert (over.output_kind, over.truncated, over.log) == (kind, True, str(log))
	assert str(log) in over.payload
	unlogged = envelope(9, None)
	assert (unlogged.output_kind, unlogged.payload, unlogged.log) == ("raw", "123456789", None)


GREEN_JUNIT = '<testsuite><testcase classname="t" name="x"/></testsuite>'


@pytest.mark.parametrize(
	("limit", "kind", "payload"),
	[(1000, "junit", GREEN_JUNIT), (40, "raw", "0 of 1 test failed")],
)
def test_a_report_without_a_failure_comes_with_the_plain_output(
	tmp_path: Path, limit: int, kind: str, payload: str
) -> None:
	report, log = tmp_path / "pytest.report", tmp_path / "pytest.log"
	report.write_text(GREEN_JUNIT)
	task = Task("pytest", name="t", agent_format=AgentFormat("--junitxml {report}", "junit", limit))
	reason = b"Coverage of 100% not reached\n"
	env = to_agent_envelope(
		task, TaskResult("t", Finished(1, 0.1, (reason,))), report_path=report, log=log
	)
	assert (env.output_kind, env.payload) == (kind, payload)
	assert env.output == "Coverage of 100% not reached"
	assert env.log == str(report)


def test_a_cut_plain_output_names_its_own_log(tmp_path: Path) -> None:
	report, log = tmp_path / "pytest.report", tmp_path / "pytest.log"
	report.write_text(GREEN_JUNIT)
	task = Task("pytest", name="t", agent_format=AgentFormat("--junitxml {report}", "junit"))
	result = TaskResult("t", Finished(1, 0.1, IMPORT_ERRORS))
	env = to_agent_envelope(task, result, report_path=report, log=log)
	assert env.output is not None
	marker, first, *rest = env.output.splitlines()
	assert marker == f"… earlier output truncated; full output: {log}"
	assert (first, len(rest)) == ("ImportError line 30", 49)
	unlogged = to_agent_envelope(task, result, report_path=report).output
	assert unlogged is not None
	assert unlogged.splitlines()[0] == "… earlier output truncated"
	whole = to_agent_envelope(task, result, tail=None, report_path=report, log=log)
	assert whole.output == "\n".join(f"ImportError line {i}" for i in range(80))


def test_agent_envelope_raw_kind_ignores_limit_and_tails_instead() -> None:
	task = Task("lint", name="lint")
	lines = tuple(f"{i}\n".encode() for i in range(60))
	env = to_agent_envelope(task, TaskResult("lint", Finished(1, 0.1, lines)), tail=5)
	assert env.output_kind == "raw"
	assert env.payload == "\n".join(str(i) for i in range(55, 60))
	assert env.truncated is True


def test_agent_envelope_path_mode_reads_report_file_not_stdout(tmp_path: Path) -> None:
	report_path = tmp_path / "report.xml"
	report_path.write_text(JUNIT)
	task = Task("pytest", name="t", agent_format=AgentFormat("--junitxml {report}", "junit"))
	env = to_agent_envelope(
		task,
		TaskResult("t", Finished(1, 0.1, (b"ignored stdout\n",))),
		report_path=report_path,
	)
	assert env.payload == JUNIT
	assert env.log == str(report_path)
	assert env.truncated is False


def test_agent_envelope_path_mode_stopped_falls_back_to_stdout(tmp_path: Path) -> None:
	"""A tool killed by signal (Stopped) after writing partial/possibly-invalid report content
	must deliver its captured stderr, not the partial file."""
	report_path = tmp_path / "report.xml"
	report_path.write_text("<partial-invalid-xml")
	task = Task("pytest", name="t", agent_format=AgentFormat("--junitxml {report}", "junit"))
	env = to_agent_envelope(
		task,
		TaskResult("t", Stopped(137, 0.1, (b"Killed by signal 9\n",))),
		report_path=report_path,
	)
	assert (env.output_kind, env.payload) == ("raw", "Killed by signal 9")


IMPORT_ERRORS = tuple(f"ImportError line {i}\n".encode() for i in range(80))


@pytest.mark.parametrize("as_the_gate_leaves_it", [True, False])
def test_a_crash_before_the_report_is_raw_and_never_omitted(
	tmp_path: Path, as_the_gate_leaves_it: bool
) -> None:
	report_path = tmp_path / "pytest.report"
	if as_the_gate_leaves_it:
		report_path.touch()
	task = Task("pytest", name="t", agent_format=AgentFormat("--junitxml {report}", "junit"))
	env = to_agent_envelope(
		task, TaskResult("t", Finished(1, 0.1, IMPORT_ERRORS)), report_path=report_path
	)
	assert env.output_kind == "raw"
	assert env.payload.splitlines() == [f"ImportError line {i}" for i in range(30, 80)]
	assert env.truncated is True
	assert env.log is None


def test_a_crash_before_the_report_keeps_within_the_limit(tmp_path: Path) -> None:
	task = Task("pytest", name="t", agent_format=AgentFormat("--junitxml {report}", "junit", 39))
	env = to_agent_envelope(
		task, TaskResult("t", Finished(1, 0.1, IMPORT_ERRORS)), report_path=tmp_path / "missing"
	)
	assert env.payload == "ImportError line 78\nImportError line 79"
	assert env.truncated is True


def test_a_spawn_error_is_raw() -> None:
	task = Task("clippy-sarif", name="s", agent_format=AgentFormat("", "sarif"))
	message = "no such file or directory: clippy-sarif"
	env = to_agent_envelope(task, TaskResult("s", Errored(127, message)))
	assert (env.output_kind, env.payload, env.truncated) == ("raw", message, False)


def test_agent_envelope_path_mode_raw_over_limit_points_at_report_file(tmp_path: Path) -> None:
	"""A ``raw`` report file is bounded like any structured payload — path mode is exactly what
	makes the pointer valid."""
	report_path = tmp_path / "report.txt"
	report_path.write_text("way too long for the limit")
	task = Task("x", name="t", agent_format=AgentFormat("--log {report}", "raw", limit=10))
	env = to_agent_envelope(task, TaskResult("t", Finished(1, 0.1, ())), report_path=report_path)
	assert "way too long" not in env.payload
	assert str(report_path) in env.payload
	assert env.output_kind == "raw"
	assert env.truncated is True


def test_agent_envelope_stdout_raw_with_limit_still_tails_not_pointers() -> None:
	task = Task("x", name="t", agent_format=AgentFormat("--verbose", "raw", limit=5))
	lines = tuple(f"{i}\n".encode() for i in range(60))
	env = to_agent_envelope(task, TaskResult("t", Finished(1, 0.1, lines)), tail=5)
	assert env.payload == "\n".join(str(i) for i in range(55, 60))
	assert "limit" not in env.payload
	assert env.truncated is True


def test_a_junit_over_the_limit_lists_its_failures(tmp_path: Path) -> None:
	report_path = tmp_path / "report.xml"
	passed = "".join(f'<testcase classname="t" name="ok{i}"/>' for i in range(999))
	report_path.write_text(JUNIT.replace("</testsuite>", f"{passed}</testsuite>"))
	task = Task("pytest", name="t", agent_format=AgentFormat("--junitxml {report}", "junit"))
	env = to_agent_envelope(task, TaskResult("t", Finished(1, 0.1, ())), report_path=report_path)
	assert (env.output_kind, env.truncated, env.log) == ("raw", True, str(report_path))
	assert env.payload == "1 of 1000 tests failed\nt::x\n  boom"


def test_a_report_that_cannot_be_read_is_raw(tmp_path: Path) -> None:
	report_path = tmp_path / "report.xml"
	report_path.write_text(JUNIT[:-5])
	task = Task("pytest", name="t", agent_format=AgentFormat("--junitxml {report}", "junit"))
	env = to_agent_envelope(
		task, TaskResult("t", Finished(1, 0.1, (b"disk full\n",))), report_path=report_path
	)
	assert (env.output_kind, env.payload) == ("raw", JUNIT[:-5])
	assert (env.output, env.log) == ("disk full", str(report_path))


def test_a_report_that_cannot_be_read_stands_in_for_a_silent_command(tmp_path: Path) -> None:
	report_path = tmp_path / "report.xml"
	report_path.write_text(JUNIT[:-5])
	task = Task("pytest", name="t", agent_format=AgentFormat("--junitxml {report}", "junit", 10))
	env = to_agent_envelope(task, TaskResult("t", Finished(1, 0.1, ())), report_path=report_path)
	assert (env.output_kind, env.payload) == ("raw", JUNIT[-15:-5])
	assert (env.truncated, env.log) == (True, str(report_path))


def test_has_failure_without_agent_format_true_when_missing() -> None:
	node = Task(("python", "-c", "raise SystemExit(1)"), name="bad")
	result = RunResult(
		returncode=1,
		results=(TaskResult("bad", Finished(1, 0.1, ())),),
		elapsed=0.1,
		interrupt_count=0,
	)
	assert has_failure_without_agent_format(node, result) is True


def test_has_failure_without_agent_format_false_when_present() -> None:
	node = Task(
		("python", "-c", "raise SystemExit(1)"),
		name="bad",
		agent_format=AgentFormat("--out sarif", "sarif"),
	)
	result = RunResult(
		returncode=1,
		results=(TaskResult("bad", Finished(1, 0.1, ())),),
		elapsed=0.1,
		interrupt_count=0,
	)
	assert has_failure_without_agent_format(node, result) is False


def test_has_failure_without_agent_format_false_when_all_pass() -> None:
	node = Task(("python", "-c", "pass"), name="ok")
	result = RunResult(
		returncode=0,
		results=(TaskResult("ok", Finished(0, 0.1, ())),),
		elapsed=0.1,
		interrupt_count=0,
	)
	assert has_failure_without_agent_format(node, result) is False


PRODUCER = Task("producer", name="producer")
CONVERTER = Task("converter", name="converter", agent_format=AgentFormat("", "sarif"))
LINT = Pipe(PRODUCER, CONVERTER, name="lint")


def _ran(*stages: tuple[str, Completion]) -> RunResult:
	return RunResult(1, tuple(TaskResult(name, completion) for name, completion in stages), 0.1)


def _summary(envelopes: tuple[wire.AgentEnvelope, ...]) -> list[tuple[str, int, str, str]]:
	return [(e.name, e.exit_code, e.output_kind, e.payload) for e in envelopes]


@pytest.mark.parametrize("agent_only", [False, True])
def test_a_failed_pipe_reports_its_last_stage_as_the_pipe_then_each_failing_stage(
	agent_only: bool,
) -> None:
	result = _ran(
		("producer", Finished(1, 0.1, (b"human-ish stderr\n",))),
		("converter", Finished(0, 0.1, (SARIF.encode(),))),
	)
	envelopes = agent_envelopes(
		Pipe(PRODUCER, CONVERTER, name="lint", agent_only=agent_only), result
	)
	assert _summary(envelopes) == [
		("lint", 1, "sarif", SARIF),
		("producer", 1, "raw", "human-ish stderr"),
	]


def test_a_failing_last_stage_is_reported_once_as_the_pipe() -> None:
	result = _ran(
		("producer", Finished(0, 0.1, ())),
		("converter", Finished(2, 0.1, (SARIF.encode(),))),
	)
	assert _summary(agent_envelopes(LINT, result)) == [("lint", 2, "sarif", SARIF)]


def test_a_pipe_exits_with_its_rightmost_failing_stage_so_sigpipe_never_masks_the_converter() -> (
	None
):
	result = _ran(
		("producer", Finished(-13, 0.1, ())),
		("converter", Finished(2, 0.1, (b"converter crashed\n",))),
	)
	assert _summary(agent_envelopes(LINT, result)) == [
		("lint", 2, "raw", "converter crashed"),
		("producer", -13, "raw", ""),
	]


def test_a_pipe_whose_last_stage_passed_exits_with_its_rightmost_failing_upstream_stage() -> None:
	result = _ran(
		("a", Finished(3, 0.1, ())),
		("b", Finished(4, 0.1, ())),
		("converter", Finished(0, 0.1, ())),
	)
	pipe = Pipe(Task("a", name="a"), Task("b", name="b"), CONVERTER, name="lint")
	assert [(e.name, e.exit_code) for e in agent_envelopes(pipe, result)] == [
		("lint", 4),
		("a", 3),
		("b", 4),
	]


def test_a_passing_pipe_reports_nothing() -> None:
	result = _ran(("producer", Finished(0, 0.1, ())), ("converter", Finished(0, 0.1, ())))
	assert agent_envelopes(LINT, result) == ()


def test_a_pipe_whose_last_stage_never_ran_reports_only_the_stage_that_failed() -> None:
	result = _ran(
		("producer", Errored(127, "no such file or directory: producer")),
		("converter", Skipped(127, "producer")),
	)
	assert _summary(agent_envelopes(LINT, result)) == [
		("producer", 127, "raw", "no such file or directory: producer"),
	]


def test_an_anonymous_pipe_is_named_after_its_stages() -> None:
	result = _ran(("producer", Finished(1, 0.1, ())), ("converter", Finished(0, 0.1, ())))
	assert agent_envelopes(Pipe(PRODUCER, CONVERTER), result)[0].name == "producer | converter"


def test_an_upstream_stage_reports_its_stderr_raw_whatever_its_kind() -> None:
	producer = Task(
		"producer", name="producer", agent_format=AgentFormat("--json", "sarif", limit=5)
	)
	result = _ran(
		("producer", Finished(1, 0.1, (b"way too long\n",))),
		("converter", Finished(0, 0.1, ())),
	)
	upstream = agent_envelopes(Pipe(producer, CONVERTER, name="lint"), result)[1]
	assert (upstream.output_kind, upstream.payload, upstream.truncated) == (
		"raw",
		"way too long",
		False,
	)


def test_a_path_mode_upstream_stage_keeps_its_report_file(tmp_path: Path) -> None:
	report = tmp_path / "junit.xml"
	report.write_text(JUNIT)
	producer = Task(
		"producer", name="producer", agent_format=AgentFormat("--junitxml {report}", "junit")
	)
	result = _ran(
		("producer", Finished(1, 0.1, (b"stderr\n",))),
		("converter", Finished(0, 0.1, ())),
	)
	upstream = agent_envelopes(Pipe(producer, CONVERTER, name="lint"), result, (report, None))[1]
	assert (upstream.output_kind, upstream.payload, upstream.log) == (
		"junit",
		JUNIT,
		str(report),
	)


def test_a_path_mode_upstream_stage_without_its_report_reports_its_stderr_raw(
	tmp_path: Path,
) -> None:
	producer = Task(
		"producer",
		name="producer",
		agent_format=AgentFormat("--junitxml {report}", "junit", limit=17),
	)
	result = _ran(
		("producer", Finished(1, 0.1, (b"ImportError: boom\n",))),
		("converter", Finished(0, 0.1, ())),
	)
	report = tmp_path / "producer.report"
	report.touch()
	upstream = agent_envelopes(Pipe(producer, CONVERTER, name="lint"), result, (report, None))[1]
	assert (upstream.output_kind, upstream.payload, upstream.truncated, upstream.log) == (
		"raw",
		"ImportError: boom",
		False,
		None,
	)


def test_a_path_mode_last_stage_reports_its_report_file_as_the_pipe(tmp_path: Path) -> None:
	report = tmp_path / "out.sarif"
	report.write_text(SARIF)
	converter = Task(
		"converter", name="converter", agent_format=AgentFormat("--output {report}", "sarif")
	)
	result = _ran(
		("producer", Finished(1, 0.1, ())),
		("converter", Finished(0, 0.1, (b"ignored\n",))),
	)
	pipe = agent_envelopes(Pipe(PRODUCER, converter, name="lint"), result, (None, report))[0]
	assert (pipe.name, pipe.payload, pipe.log) == ("lint", SARIF, str(report))


def test_pipe_envelopes_pair_with_their_stages_amid_other_leaves() -> None:
	result = _ran(
		("a", Finished(1, 0.1, (b"A\n",))),
		("producer", Finished(0, 0.1, ())),
		("converter", Finished(1, 0.1, (b"C\n",))),
		("d", Finished(1, 0.1, (b"D\n",))),
	)
	envelopes = agent_envelopes(Parallel(Task("a", name="a"), LINT, Task("d", name="d")), result)
	assert [(e.name, e.payload) for e in envelopes] == [("a", "A"), ("lint", "C"), ("d", "D")]


@pytest.mark.parametrize(
	("converter", "expected"),
	[(CONVERTER, False), (Task("converter", name="converter"), True)],
)
def test_a_failed_pipe_lacks_agent_format_only_when_its_last_stage_does(
	converter: Task, expected: bool
) -> None:
	result = _ran(("producer", Finished(1, 0.1, ())), ("converter", Finished(0, 0.1, ())))
	assert has_failure_without_agent_format(Pipe(PRODUCER, converter), result) is expected


NOT_FOUND = "no such file or directory: x"


@pytest.mark.parametrize(
	("node", "result"),
	[
		(
			Pipe(PRODUCER, Task("converter", name="converter")),
			_ran(("producer", Errored(127, NOT_FOUND)), ("converter", Skipped(127, "producer"))),
		),
		(
			Pipe(PRODUCER, Task("converter", name="converter")),
			_ran(("producer", Stopped(0, 0.1, ())), ("converter", Errored(127, NOT_FOUND))),
		),
		(PRODUCER, _ran(("producer", Errored(127, NOT_FOUND)))),
	],
)
def test_a_command_that_never_ran_is_not_blamed_on_its_agent_format(
	node: TaskNode, result: RunResult
) -> None:
	assert has_failure_without_agent_format(node, result) is False


@pytest.mark.parametrize(
	("node", "stages", "expected"),
	[
		(PRODUCER, 1, True),
		(Pipe(PRODUCER, CONVERTER), 2, False),
	],
)
def test_the_tip_ignores_a_truncated_upstream_stderr(
	node: TaskNode, stages: int, expected: bool
) -> None:
	result = _ran(
		*(
			("producer", Finished(1, 0.1, IMPORT_ERRORS)),
			("converter", Finished(0, 0.1, (b"SARIF\n",))),
		)[:stages]
	)
	envelopes = agent_envelopes(node, result)
	assert envelopes[-1].truncated is True
	reports = (None,) * stages
	assert has_truncation_agent_format_can_change(node, result, reports, envelopes) is expected


async def test_the_gate_hands_a_failed_agent_only_pipe_its_structured_output() -> None:
	producer = Task(
		(
			"python",
			"-c",
			'import sys; print(\'{"msg": "unused var"}\'); '
			"print('human-ish stderr', file=sys.stderr); sys.exit(1)",
		),
		name="producer",
	)
	converter = Task(
		("python", "-c", f"import sys; assert 'unused var' in sys.stdin.read(); print('{SARIF}')"),
		name="converter",
		agent_format=AgentFormat("", "sarif"),
	)
	outcome = await run_gate(Pipe(producer, converter, agent_only=True, name="lint"), ())
	diagnostics = to_gate_response(outcome, None, wire.GateRerun(root=".")).diagnostics
	assert diagnostics is not None
	assert [(e.name, e.exit_code, e.output_kind, e.payload.splitlines()) for e in diagnostics] == [
		("lint", 1, "sarif", [SARIF]),
		("producer", 1, "raw", ["human-ish stderr"]),
	]


@pytest.mark.parametrize("changed", [(), ("a.py",)])
async def test_an_anonymous_pipe_keeps_its_name_in_every_gate(changed: tuple[str, ...]) -> None:
	pipe = Pipe(
		Task(("python", "-c", "raise SystemExit(1)", "{paths}"), paths="."),
		Task(("python", "-c", "pass"), agent_format=AgentFormat("--out {report}", "sarif")),
	)
	outcome = await run_gate(Parallel(pipe), changed)
	diagnostics = to_gate_response(outcome, None, wire.GateRerun()).diagnostics
	assert diagnostics is not None
	assert [envelope.name for envelope in diagnostics] == [
		"python -c raise SystemExit(1) {paths} | python -c pass",
		"python -c raise SystemExit(1) {paths}",
	]


_PYPROJECT = Path("/proj/pyproject.toml")


def test_to_check_response_inert_paths_task_carries_warning() -> None:
	state = LoadOk(
		tasks={"cargo": Task("cargo build", name="cargo", paths=".")},
		source=_PYPROJECT,
		scope_effects={},
	)
	resp = to_check_response(state)
	assert resp.status == "ok"
	assert len(resp.warnings) == 1
	assert "cargo" in resp.warnings[0]
	assert "paths=" in resp.warnings[0]


def test_to_check_response_clean_tree_has_no_warnings() -> None:
	state = LoadOk(
		tasks={"cargo": Task("cargo build", name="cargo")}, source=_PYPROJECT, scope_effects={}
	)
	assert to_check_response(state).warnings == ()


def test_to_check_response_surfaces_naming_warnings() -> None:
	state = LoadOk(
		tasks={"cargo": Task("cargo build", name="cargo")},
		source=_PYPROJECT,
		scope_effects={},
		naming_warnings=("task 'fix' passes name='fix', ...",),
	)
	assert to_check_response(state).warnings == ("task 'fix' passes name='fix', ...",)


def test_to_check_response_dedupes_shared_node() -> None:
	shared = Task("cargo build", name="cargo", paths=".")
	state = LoadOk(tasks={"a": shared, "b": shared}, source=_PYPROJECT, scope_effects={})
	assert len(to_check_response(state).warnings) == 1
