# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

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
	from camas.v0.task import TaskNode


async def _resp(
	node: TaskNode, *, verbosity: Verbosity = "failures", tail: int = 50
) -> wire.RunResponse:
	return to_run_response(node, await run(node, interactive=False), verbosity=verbosity, tail=tail)


def test_to_plan_response_marks_every_leaf_planned() -> None:
	node = Parallel(Task("a", name="a"), Task("b", name="b"), name="grp")
	resp = to_plan_response(node)
	assert (resp.returncode, resp.passed, resp.failed, resp.skipped, resp.planned) == (
		0,
		0,
		0,
		0,
		2,
	)
	assert [leaf.name for leaf in resp.leaves] == ["a", "b"]
	assert all(isinstance(leaf.completion, wire.Planned) for leaf in resp.leaves)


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


async def test_failures_verbosity_shows_only_failed_output() -> None:
	node = Parallel(
		Task(("python", "-c", "print('ok')"), name="good"),
		Task(("python", "-c", "import sys; print('boom'); sys.exit(1)"), name="bad"),
	)
	resp = await _resp(node, verbosity="failures")
	good = next(leaf for leaf in resp.leaves if leaf.name == "good").completion
	bad = next(leaf for leaf in resp.leaves if leaf.name == "bad").completion
	assert isinstance(good, wire.Finished)
	assert good.output == []
	assert isinstance(bad, wire.Finished)
	assert any("boom" in line for line in bad.output)


async def test_summary_verbosity_omits_all_output() -> None:
	node = Task(("python", "-c", "import sys; print('x'); sys.exit(1)"), name="t")
	resp = await _resp(node, verbosity="summary")
	comp = resp.leaves[0].completion
	assert isinstance(comp, wire.Finished)
	assert comp.output == []


async def test_full_verbosity_includes_passing_output_with_truncation() -> None:
	node = Task(("python", "-c", "for i in range(10): print(i)"), name="many")
	resp = await _resp(node, verbosity="full", tail=3)
	comp = resp.leaves[0].completion
	assert isinstance(comp, wire.Finished)
	assert comp.output == ["7", "8", "9"]
	assert resp.truncated is True
	assert resp.leaves[0].command.startswith("python -c")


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
	assert comp.output == ["bye"]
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
	env = to_agent_envelope(task, TaskResult("lint", Finished(1, 0.1, (b"E1\n", b"E2\n"))))
	assert (env.name, env.exit_code, env.output_kind) == ("lint", 1, "sarif")
	assert env.payload == "E1\nE2"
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


def test_agent_envelope_over_limit_is_replaced_with_pointer_not_tailed() -> None:
	task = Task("lint", name="lint", agent_format=AgentFormat("--out sarif", "sarif", limit=10))
	env = to_agent_envelope(task, TaskResult("lint", Finished(1, 0.1, (b"way too long\n",))))
	assert "way too long" not in env.payload
	assert "limit" in env.payload
	assert env.truncated is True


def test_agent_envelope_raw_kind_ignores_limit_and_tails_instead() -> None:
	task = Task("lint", name="lint")
	lines = tuple(f"{i}\n".encode() for i in range(60))
	env = to_agent_envelope(task, TaskResult("lint", Finished(1, 0.1, lines)), tail=5)
	assert env.output_kind == "raw"
	assert env.payload == "\n".join(str(i) for i in range(55, 60))
	assert env.truncated is True


def test_agent_envelope_path_mode_reads_report_file_not_stdout(tmp_path: Path) -> None:
	report_path = tmp_path / "report.xml"
	report_path.write_text("<xml/>")
	task = Task("pytest", name="t", agent_format=AgentFormat("--junitxml {report}", "junit"))
	env = to_agent_envelope(
		task,
		TaskResult("t", Finished(1, 0.1, (b"ignored stdout\n",))),
		report_path=report_path,
	)
	assert env.payload == "<xml/>"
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


def test_agent_envelope_path_mode_over_limit_points_at_report_file(tmp_path: Path) -> None:
	report_path = tmp_path / "report.xml"
	report_path.write_text("way too long for the limit")
	task = Task(
		"pytest",
		name="t",
		agent_format=AgentFormat("--junitxml {report}", "junit", limit=10),
	)
	env = to_agent_envelope(task, TaskResult("t", Finished(1, 0.1, ())), report_path=report_path)
	assert str(report_path) in env.payload
	assert env.log == str(report_path)
	assert env.truncated is True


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
		("converter", Finished(0, 0.1, (b"SARIF<x>\n",))),
	)
	envelopes = agent_envelopes(
		Pipe(PRODUCER, CONVERTER, name="lint", agent_only=agent_only), result
	)
	assert _summary(envelopes) == [
		("lint", 1, "sarif", "SARIF<x>"),
		("producer", 1, "raw", "human-ish stderr"),
	]


def test_a_failing_last_stage_is_reported_once_as_the_pipe() -> None:
	result = _ran(
		("producer", Finished(0, 0.1, ())),
		("converter", Finished(2, 0.1, (b"SARIF<>\n",))),
	)
	assert _summary(agent_envelopes(LINT, result)) == [("lint", 2, "sarif", "SARIF<>")]


def test_a_pipe_exits_with_its_rightmost_failing_stage_so_sigpipe_never_masks_the_converter() -> (
	None
):
	result = _ran(
		("producer", Finished(-13, 0.1, ())),
		("converter", Finished(2, 0.1, (b"converter crashed\n",))),
	)
	assert _summary(agent_envelopes(LINT, result)) == [
		("lint", 2, "sarif", "converter crashed"),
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
	report.write_text("<xml/>")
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
		"<xml/>",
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
	report.write_text("{sarif}")
	converter = Task(
		"converter", name="converter", agent_format=AgentFormat("--output {report}", "sarif")
	)
	result = _ran(
		("producer", Finished(1, 0.1, ())),
		("converter", Finished(0, 0.1, (b"ignored\n",))),
	)
	pipe = agent_envelopes(Pipe(PRODUCER, converter, name="lint"), result, (None, report))[0]
	assert (pipe.name, pipe.payload, pipe.log) == ("lint", "{sarif}", str(report))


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
		("python", "-c", "import sys; print('SARIF<' + sys.stdin.read().strip() + '>')"),
		name="converter",
		agent_format=AgentFormat("", "sarif"),
	)
	outcome = await run_gate(Pipe(producer, converter, agent_only=True, name="lint"), ())
	diagnostics = to_gate_response(outcome, None, wire.GateRerun(root=".")).diagnostics
	assert diagnostics is not None
	assert [(e.name, e.exit_code, e.output_kind, e.payload.splitlines()) for e in diagnostics] == [
		("lint", 1, "sarif", ['SARIF<{"msg": "unused var"}>']),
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
