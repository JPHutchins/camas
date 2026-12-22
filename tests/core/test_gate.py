# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from camas import AgentFormat, Parallel, Pipe, Sequential, Task
from camas.core import timings
from camas.core.completion import RunResult
from camas.core.gate import (
	REPORT_DIR_PREFIX,
	GateOutcome,
	decision_of,
	prune_stale_report_dirs,
	run_gate,
	settle,
	uses_path_mode,
	with_agent_format,
)
from camas.core.matrix import resolve_cmd
from camas.core.task import task_label
from camas.core.timings import CacheKey, TaskTiming
from camas.core.traversal import flatten_leaves
from camas.v0.completion import Finished, Skipped

if TYPE_CHECKING:
	from camas.v0.task import TaskNode


CHECK_PASS = Task(("python", "-c", "pass"), name="check")
CHECK_FAIL = Task(("python", "-c", "raise SystemExit(1)"), name="check")


def test_decision_of() -> None:
	assert decision_of("green") == "continue"
	assert decision_of("needs_reasoning") == "block"


async def test_gate_pass_is_green() -> None:
	out = await run_gate(Parallel(CHECK_PASS), ())
	assert out.residual_class == "green"
	assert out.node is not None
	assert out.result is not None
	assert out.result.returncode == 0
	assert decision_of(out.residual_class) == "continue"


async def test_gate_failing_check_needs_reasoning() -> None:
	out = await run_gate(Parallel(CHECK_FAIL), ())
	assert out.residual_class == "needs_reasoning"
	assert out.result is not None
	assert out.result.returncode != 0
	assert decision_of(out.residual_class) == "block"


async def test_gate_with_no_paths_carries_resolved_commands() -> None:
	"""``GateOutcome.node`` is what the gate response renders — even a whole-tree gate must carry
	the resolved command, not the author's ``{paths}`` template."""
	out = await run_gate(
		Parallel(Task(("python", "-c", "pass", "{paths}"), name="ok", paths=".")),
		(),
	)
	assert out.node is not None
	assert [info.task.cmd for info in flatten_leaves(out.node)] == [
		("python", "-c", "pass", "."),
	]


async def test_gate_scoped_to_nothing_is_green_noop() -> None:
	node = Task(("cargo", "check", "{paths}"), name="rust", paths="rust")
	assert await run_gate(node, ("src/app.py",)) == GateOutcome(
		"green", None, None, None, "No task leaf covers src/app.py — nothing to run."
	)


async def test_gate_threads_base_into_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
	captured: dict[str, Path | None] = {}

	async def fake_run(
		node: TaskNode,
		*,
		jobs: int | None = None,
		base: Path | None = None,
		interactive: bool = True,
		leaf_color: bool = True,
		identities: tuple[CacheKey, ...] | None = None,
		whole_agent_only_pipes: bool = False,
	) -> RunResult:
		captured["base"] = base
		return RunResult(0, (), 0.0)

	monkeypatch.setattr("camas.core.gate.run", fake_run)
	await run_gate(Parallel(CHECK_PASS), (), base=tmp_path)
	assert captured["base"] == tmp_path


async def test_gate_runs_untimed_check_under_budget() -> None:
	out = await run_gate(Parallel(CHECK_PASS), (), under=1.0, timings={})
	assert out.residual_class == "green"
	assert out.result is not None
	assert out.budget is not None


async def test_gate_budget_runs_fitting_check() -> None:
	out = await run_gate(
		Parallel(CHECK_PASS),
		(),
		under=1.0,
		timings={CacheKey(task_label(CHECK_PASS), 0): TaskTiming(0.01, 1)},
	)
	assert out.residual_class == "green"
	assert out.result is not None


async def test_gate_budget_skips_over_budget_check() -> None:
	out = await run_gate(
		Parallel(CHECK_PASS),
		(),
		under=0.001,
		timings={CacheKey(task_label(CHECK_PASS), 0): TaskTiming(99.0, 1)},
	)
	assert out.residual_class == "green"
	assert out.result is None
	assert out.budget is not None
	assert out.budget.runnable == ()
	assert [o.task.name for o in out.budget.excluded] == [CHECK_PASS.name]


async def test_gate_budget_drops_the_last_runnable_leaf() -> None:
	"""The keep-whole re-validation: scoping prunes the untimed sibling, the over-budget
	stage drops with it, and the gate reads green with nothing run."""
	gen = Task("cargo clippy", name="gen")
	sarif = Task("clippy-sarif {paths}", name="sarif", paths="docs")
	out = await run_gate(
		Pipe(gen, sarif),
		("src/x.rs",),
		under=1.0,
		timings={CacheKey("gen", 0): TaskTiming(9.0, 5)},
	)
	assert out.residual_class == "green"
	assert out.result is None


def test_with_agent_format_appends_to_tuple_command(tmp_path: Path) -> None:
	t = Task(("ruff", "check", "."), agent_format=AgentFormat("--output-format sarif", "sarif"))
	result = with_agent_format(t, tmp_path)
	assert isinstance(result.node, Task)
	assert result.node.cmd == ("ruff", "check", ".", "--output-format", "sarif")
	assert result.report_paths == (None,)


def test_with_agent_format_recurses_groups_and_leaves_plain_untouched(tmp_path: Path) -> None:
	fmt = Task("ruff check .", name="lint", agent_format=AgentFormat("--out sarif", "sarif"))
	plain = Task("mypy .", name="types")
	out = with_agent_format(Sequential(fmt, plain), tmp_path).node
	assert isinstance(out, Sequential)
	first, second = out.tasks
	assert isinstance(first, Task)
	assert isinstance(second, Task)
	assert first.cmd == "ruff check . --out sarif"
	assert second.cmd == "mypy ."


def test_with_agent_format_substitutes_report_token(tmp_path: Path) -> None:
	t = Task("pytest", agent_format=AgentFormat("--junitxml {report}", "junit"))
	result = with_agent_format(t, tmp_path)
	assert isinstance(result.node, Task)
	assert "{report}" not in result.node.cmd
	report_path = result.report_paths[0]
	assert report_path is not None
	assert report_path.parent == tmp_path
	assert str(report_path) in result.node.cmd


def test_with_agent_format_report_path_backslashes_survive_into_argv(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	"""A substituted report path is never re-parsed through POSIX shlex — a Windows temp path
	must reach the argv with its backslashes intact, on every platform.
	"""
	windows_path = "C:\\Users\\x\\tmp.report"

	def _fixed_path(_report_dir: Path) -> Path:
		return Path(windows_path)

	monkeypatch.setattr("camas.core.gate._allocate_report_path", _fixed_path)
	from_tuple = with_agent_format(
		Task(("pytest",), agent_format=AgentFormat("--junitxml={report}", "junit")), tmp_path
	)
	assert isinstance(from_tuple.node, Task)
	assert from_tuple.node.cmd == ("pytest", f"--junitxml={windows_path}")
	from_str = with_agent_format(
		Task("pytest", agent_format=AgentFormat("--junitxml {report}", "junit")), tmp_path
	)
	assert isinstance(from_str.node, Task)
	assert isinstance(from_str.node.cmd, str)
	assert resolve_cmd(from_str.node.cmd) == ("pytest", "--junitxml", windows_path)


def test_prune_stale_report_dirs_removes_only_stale(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	monkeypatch.setattr("camas.core.gate.tempfile.gettempdir", lambda: str(tmp_path))
	stale = tmp_path / f"{REPORT_DIR_PREFIX}stale"
	fresh = tmp_path / f"{REPORT_DIR_PREFIX}fresh"
	stale.mkdir()
	fresh.mkdir()
	old = time.time() - 7200.0
	os.utime(stale, (old, old))
	prune_stale_report_dirs()
	assert not stale.exists()
	assert fresh.exists()


def test_uses_path_mode_detects_report_token() -> None:
	assert uses_path_mode(Task("pytest", agent_format=AgentFormat("--junitxml {report}", "junit")))
	assert not uses_path_mode(
		Task("ruff check .", agent_format=AgentFormat("--out sarif", "sarif"))
	)
	assert not uses_path_mode(Task("mypy ."))


async def test_gate_path_mode_reads_report_file_after_run() -> None:
	report_marker = "REPORT_CONTENT"
	writer = Task(
		("python", "-c", f"import sys; open(sys.argv[1], 'w').write('{report_marker}')"),
		name="writer",
		agent_format=AgentFormat("{report}", "junit"),
	)
	out = await run_gate(Parallel(writer), ())
	assert out.residual_class == "green"
	assert out.report_paths[0] is not None
	assert out.report_paths[0].read_text() == report_marker


async def test_gate_tags_residual_with_agent_format_kind() -> None:
	chk = Task(
		("python", "-c", "import sys; sys.exit(1)"),
		name="lint",
		agent_format=AgentFormat("--quiet", "sarif"),
	)
	out = await run_gate(Parallel(chk), ())
	assert out.residual_class == "needs_reasoning"


async def test_gate_canonical_survives_agent_format_rewriting_the_command() -> None:
	"""``agent_format`` appends to the command *after* scoping already rewrote it, so a nameless leaf
	would report a third label again. The carried identity has to be computed before either rewrite, or
	the observation lands under something the budget cannot read — the #218 failure, one rewrite
	further along.
	"""
	leaf = Task(
		("python", "-c", "pass", "{paths}"),
		paths=".",
		agent_format=AgentFormat("--output-format sarif", "sarif"),
	)
	outcome = await run_gate(Parallel(leaf), ("a.py",))
	assert outcome.result is not None
	reported = outcome.result.results[0].name
	assert reported == "python -c pass {paths}"
	assert outcome.result.results[0].identity == CacheKey("python -c pass .", 1)


@pytest.mark.parametrize("changed", [(), ("a.py",), ("a.py", "b.py")])
async def test_gate_names_are_the_ones_the_author_wrote(changed: tuple[str, ...]) -> None:
	fails = ("python", "-c", "raise SystemExit(1)", "{paths}")
	leaf = Task(fails, paths=".", agent_format=AgentFormat("--out {report}", "sarif"))
	outcome = await run_gate(Sequential(leaf, Task("after")), changed)
	assert outcome.result is not None
	first, after = outcome.result.results
	assert first.name == "python -c raise SystemExit(1) {paths}"
	assert after.completion == Skipped(1, first.name)


async def test_settle_without_a_fix_node_runs_nothing(tmp_path: Path) -> None:
	assert await settle(None, ("a.py",), camas_dir=tmp_path) is None


async def test_settle_runs_nothing_when_no_fix_leaf_covers_the_change(tmp_path: Path) -> None:
	fix = Task(("python", "-c", "raise SystemExit(9)", "{paths}"), name="fmt", paths="src")
	assert await settle(fix, ("docs/a.md",), camas_dir=tmp_path) is None


async def test_settle_runs_the_fix_scoped_to_the_change_and_records_it(tmp_path: Path) -> None:
	fix = Task(
		("python", "-c", "import sys; print(sys.argv[1:])", "{paths}"), name="fmt", paths="."
	)
	result = await settle(fix, ("src/a.py",), camas_dir=tmp_path)
	assert result is not None
	completion = result.results[0].completion
	assert isinstance(completion, Finished)
	assert b"".join(completion.output).strip() == b"['src/a.py']"
	assert timings.load(tmp_path)


def _writes(name: str, *paths: str) -> Task:
	code = f"import pathlib, sys; pathlib.Path({name!r}).write_text(' '.join(sys.argv[1:]))"
	return Task(("python", "-c", code, *paths), name=name, mutates=True)


def _written(directory: Path) -> set[str]:
	return {path.name for path in directory.iterdir()}


@pytest.mark.parametrize(
	("only_scoped_fixes", "ran"),
	[(False, {"anywhere", "listed", "piped"}), (True, {"listed", "piped"})],
)
async def test_settle_can_leave_out_the_fixes_that_no_path_narrows(
	tmp_path: Path, only_scoped_fixes: bool, ran: set[str]
) -> None:
	fix = Sequential(
		_writes("anywhere"),
		Parallel(_writes("listed", "{paths}"), Pipe(Task("echo x"), _writes("piped", "{paths}"))),
	)
	await settle(fix, ("a.py",), camas_dir=None, base=tmp_path, only_scoped_fixes=only_scoped_fixes)
	assert _written(tmp_path) == ran
	assert (tmp_path / "listed").read_text() == "a.py"


@pytest.mark.parametrize(
	"fix",
	[
		_writes("anywhere"),
		Pipe(Task("echo x"), _writes("anywhere")),
		Pipe(_writes("anywhere"), _writes("listed", "{paths}")),
		Pipe(_writes("listed", "{paths}"), _writes("anywhere")),
		Pipe(_writes("{V}"), _writes("listed-{V}", "{paths}"), matrix={"V": ("1", "2")}),
	],
)
async def test_settle_runs_no_fix_that_writes_beyond_the_paths(
	tmp_path: Path, fix: TaskNode
) -> None:
	assert (
		await settle(fix, ("a.py",), camas_dir=None, base=tmp_path, only_scoped_fixes=True) is None
	)
	assert _written(tmp_path) == set()
