# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

"""The headless ``camas mcp gate`` CLI verb: arg parsing, the PostToolBatch-event stdin
delivery, the verdict JSON + exit code, and the residual-to-stderr block path."""

from __future__ import annotations

import io
import json
import os
import shlex
import shutil
import subprocess
import sys
import sysconfig
import time
from pathlib import Path

import pytest

from camas.core import timings
from camas.core.exclusive import exclusive
from camas.core.hook_event import HookEvent, event_from_stdin
from camas.core.timings import CacheKey, Observation
from camas.mcp import serve, wire
from camas.mcp.forward import own_command

from ..repositories import track_files, write_files
from .checkouts import write_program


@pytest.fixture(autouse=True)
def no_ambient_project_or_event(monkeypatch: pytest.MonkeyPatch) -> None:
	for name in ("CAMAS_PROJECT_DIR", "CLAUDE_PROJECT_DIR"):
		monkeypatch.delenv(name, raising=False)
	monkeypatch.setattr("sys.stdin", io.StringIO(""))


@pytest.fixture(autouse=True)
def settled(monkeypatch: pytest.MonkeyPatch) -> list[HookEvent]:
	"""Every nudge here finds its sibling Stop fix already settled — the events it waited on,
	recorded instead of polled (:func:`camas.core.hook_event.await_settled` has its own tests)."""
	waited: list[HookEvent] = []

	def already_settled(event: HookEvent) -> bool:
		waited.append(event)
		return True

	monkeypatch.setattr(serve, "await_settled", already_settled)
	return waited


_TASKS = (
	"from camas import Config, Task\n\ncheck = Task(\n"
	'\t("python", "-c", "import pathlib, sys; sys.exit({marker!r} in pathlib.Path(\'sample.py\').read_text())"),\n'
	'\tname="check",\n)\n_ = Config(default_task=check)\n'
)


def _chdir_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, marker: str) -> None:
	monkeypatch.chdir(tmp_path)
	(tmp_path / "tasks.py").write_text(_TASKS.format(marker=marker))


def test_parse_gate_args() -> None:
	args = serve.parse_gate_args(
		["check", "--paths", "a.py", "--paths", "b.py", "--under", "5", "--jobs", "2"]
	)
	assert args == serve.GateArgs(task="check", paths=("a.py", "b.py"), under=5.0, jobs=2)
	assert serve.parse_gate_args(["--paths", "a.py, b.py", "--paths", "c.py"]).paths == (
		"a.py",
		"b.py",
		"c.py",
	)
	assert serve.parse_gate_args(["--paths", ""]).paths == ("",)


def test_parse_gate_args_defaults() -> None:
	assert serve.parse_gate_args([]) == serve.GateArgs(task=None, paths=(), under=None, jobs=None)


def test_parse_gate_args_under_accepts_duration_suffix() -> None:
	"""``--under`` takes a suffixed duration, not just a bare number of seconds — the top-level
	``camas --under`` gotcha (argparse ``type=float`` rejecting ``5s``) fixed for ``camas mcp
	gate`` too."""
	assert serve.parse_gate_args(["--under", "5s"]).under == 5.0
	assert serve.parse_gate_args(["--under", "500ms"]).under == 0.5


def test_parse_gate_args_nudge_flag() -> None:
	assert serve.parse_gate_args(["--nudge"]).nudge is True
	assert serve.parse_gate_args([]).nudge is False


def test_parse_gate_args_nudge_exit_and_root() -> None:
	args = serve.parse_gate_args(["--nudge", "--nudge-exit", "3", "--root", "../other"])
	assert (args.nudge_exit, args.root) == (3, "../other")
	assert serve.parse_gate_args(["--nudge"]).nudge_exit == 2


_REGATE = f"{shlex.join(own_command())} mcp gate"


def _arguments(rerun: wire.GateRerun) -> list[str]:
	return shlex.split(serve.rerun_command(rerun).removeprefix(_REGATE))


def test_rerun_command() -> None:
	rerun = wire.GateRerun(root="/a b", task="check", paths=("a.py", "b.py"), under=5.0, jobs=1)
	assert serve.rerun_command(rerun) == (
		f"{_REGATE} check --root '/a b' --paths=a.py --paths=b.py --under 5.0 --jobs 1"
	)
	assert serve.rerun_command(wire.GateRerun(root="/a")) == f"{_REGATE} --root /a"


def test_rerun_command_widens_to_the_project_for_a_name_the_flag_would_split() -> None:
	rerun = wire.GateRerun(root="/a", paths=("a,b.py", "c.py"))
	assert serve.rerun_command(rerun) == f"{_REGATE} --root /a"


@pytest.mark.parametrize("name", ["-a.py", "--under", "a b=c.py", "it's.py"])
def test_the_gate_takes_any_name_from_the_rerun_command(name: str) -> None:
	arguments = _arguments(wire.GateRerun(root="/a", paths=(name, "b.py")))
	assert serve.parse_gate_args(arguments).paths == (name, "b.py")


def test_the_rerun_command_gates_the_same_checkout_from_another_one(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	red, green = tmp_path / "red", tmp_path / "green"
	for directory, content in ((red, "FIXME"), (green, "ok")):
		directory.mkdir()
		_chdir_project(directory, monkeypatch, "FIXME")
		(directory / "sample.py").write_text(content)
	assert serve.gate_cli(["--root", str(red), "--paths", "sample.py", "--jobs", "1"]) == 2
	rerun = wire.GateResponse.model_validate_json(capsys.readouterr().out).rerun
	assert rerun is not None
	assert rerun.jobs == 1
	assert serve.gate_cli(_arguments(rerun)) == 2
	assert wire.GateResponse.model_validate_json(capsys.readouterr().out).rerun == rerun


def test_the_printed_command_starts_the_camas_that_printed_it(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	program = shutil.which("camas", path=sysconfig.get_path("scripts"))
	if program is None:  # pragma: no cover — only hermetic builds install it elsewhere
		pytest.skip("needs the program of the environment that runs the tests")
	red, elsewhere = tmp_path / "red", tmp_path / "elsewhere"
	red.mkdir()
	elsewhere.mkdir()
	(red / "tasks.py").write_text(_TASKS.format(marker="FIXME"))
	(red / "sample.py").write_text("FIXME")
	write_program(tmp_path / "other", "camas")
	monkeypatch.setenv("PATH", os.pathsep.join((str(tmp_path / "other"), os.environ["PATH"])))

	def gated(command: str, cwd: Path) -> tuple[int, str]:
		name, *arguments = shlex.split(command)
		run = subprocess.run(
			[str(shutil.which(name)), *arguments],
			cwd=cwd,
			stdin=subprocess.DEVNULL,
			capture_output=True,
			encoding="utf-8",
			check=False,
		)
		return run.returncode, run.stderr.partition("Re-gate this scope: ")[2]

	first = gated(shlex.join((program, "mcp", "gate", "--paths", "sample.py")), red)
	printed = first[1].partition(" (read-only")[0]
	assert first[0] == 2
	assert Path(shlex.split(printed)[0]).stem == "camas"
	assert gated(printed, elsewhere) == first


def test_gate_cli_green(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	_chdir_project(tmp_path, monkeypatch, "FIXME")
	(tmp_path / "sample.py").write_text("ok = 1\n")
	assert serve.gate_cli(["--paths", "sample.py"]) == 0
	out = json.loads(capsys.readouterr().out)
	assert out["decision"] == "continue"
	assert out["residual_class"] == "green"
	assert out["rerun"] is None
	assert "warnings" not in out


def test_gate_cli_anchors_leaf_cwd_to_tasks_dir_from_subdir(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	"""Invoked from a child cwd, the leaf spawns in the resolved tasks.py directory (the rebasing
	frame), not the process cwd — matching the MCP server's ``base_for``.
	"""
	write_files(tmp_path, "x.py")
	root = tmp_path.resolve()
	script = (
		"import pathlib, sys; "
		f"sys.exit(0 if pathlib.Path.cwd().resolve() == pathlib.Path({str(root)!r}).resolve() else 1)"
	)
	(tmp_path / "tasks.py").write_text(
		"from camas import Config, Task\n"
		f"check = Task(('python', '-c', {script!r}), name='check')\n"
		"_ = Config(default_task=check)\n"
	)
	sub = tmp_path / "sub"
	sub.mkdir()
	monkeypatch.chdir(sub)
	assert serve.gate_cli(["--paths", "x.py"]) == 0
	assert json.loads(capsys.readouterr().out)["decision"] == "continue"


def test_gate_cli_block_prints_residual_to_stderr(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	_chdir_project(tmp_path, monkeypatch, "FIXME")
	(tmp_path / "sample.py").write_text("FIXME\n")
	assert serve.gate_cli(["--paths", "sample.py"]) == 2
	captured = capsys.readouterr()
	assert json.loads(captured.out)["decision"] == "block"
	assert f"Re-gate this scope: {_REGATE}" in captured.err


def test_gate_cli_unfilled_required_axis_blocks(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	"""A check node with an empty-value matrix axis would expand to zero leaves and false-green;
	the gate errors to stderr and blocks (exit 2) rather than reporting a green continue."""
	monkeypatch.chdir(tmp_path)
	(tmp_path / "tasks.py").write_text(
		"from camas import Config, Parallel, Task\n"
		'check = Parallel(Task("echo {version}"), matrix={"version": ()}, name="check")\n'
		"_ = Config(default_task=check)\n"
	)
	assert serve.gate_cli(["--paths", "sample.py"]) == 2
	assert "required but unset" in capsys.readouterr().err


def test_gate_cli_nudge_green_is_silent(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	_chdir_project(tmp_path, monkeypatch, "FIXME")
	(tmp_path / "sample.py").write_text("ok = 1\n")
	assert serve.gate_cli(["--paths", "sample.py", "--nudge"]) == 0
	captured = capsys.readouterr()
	assert captured.out == ""
	assert captured.err == ""


def test_gate_cli_nudge_block_prints_fixer_ladder_nudge_to_stderr(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	_chdir_project(tmp_path, monkeypatch, "FIXME")
	(tmp_path / "sample.py").write_text("FIXME\n")
	assert serve.gate_cli(["--paths", "sample.py", "--nudge"]) == 2
	captured = capsys.readouterr()
	assert captured.out == ""
	assert "camas-lint-fixer-haiku" in captured.err
	assert "camas-test-fixer" in captured.err
	assert "not green" in captured.err


def test_nudge_text_quotes_diagnostics() -> None:
	resp = wire.GateResponse(
		decision="block",
		residual_class="needs_reasoning",
		diagnostics=(
			wire.AgentEnvelope(
				name="lint", exit_code=1, output_kind="raw", payload="x", truncated=True
			),
		),
		rerun=wire.GateRerun(root="."),
	)
	text = serve.nudge_text(resp)
	assert "lint (exit 1, raw)" in text
	assert "… truncated" in text
	assert "camas-lint-fixer-sonnet" in text


_FIX_ONLY_TASKS = (
	"from camas import Claude, Config, Task\n"
	'tidy = Task(("python", "-c", "pass"), name="tidy", mutates=True, paths=".")\n'
	"_ = Config(agent=Claude(fix=tidy))\n"
)


def _stop_event(prompt_id: str, **extra: object) -> str:
	return json.dumps(
		{"session_id": "s-1", "prompt_id": prompt_id, "hook_event_name": "Stop", **extra}
	)


def test_gate_cli_nudge_fix_only_project_exits_zero(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	"""A fix-only project has nothing to gate — the async Stop hook must not rewake the agent
	over a configuration state (the harness rewake-loop regression).
	"""
	monkeypatch.chdir(tmp_path)
	(tmp_path / "tasks.py").write_text(_FIX_ONLY_TASKS)
	assert serve.gate_cli(["--nudge"]) == 0
	assert "no check node" in capsys.readouterr().err


def test_gate_cli_nudge_waits_for_the_stop_fix_before_it_checks(
	tmp_path: Path,
	monkeypatch: pytest.MonkeyPatch,
	capsys: pytest.CaptureFixture[str],
	settled: list[HookEvent],
) -> None:
	"""The async nudge runs in parallel with its sibling Stop fix, so before a check that may
	wake the agent it waits for that fix to settle; a nudge that cannot wake, a plain gate, and a
	project registering no fix node wait for nothing."""
	_chdir_project(tmp_path, monkeypatch, "FIXME")
	(tmp_path / "sample.py").write_text("FIXME\n")
	marker_dir = tmp_path / "markers"
	marker_dir.mkdir()
	monkeypatch.setattr("camas.mcp.serve.tempfile.gettempdir", lambda: str(marker_dir))
	monkeypatch.setattr("sys.stdin", io.StringIO(_stop_event("p-0")))
	assert serve.gate_cli(["--nudge"]) == 2
	assert settled == []
	(tmp_path / "tasks.py").write_text(
		(tmp_path / "tasks.py").read_text()
		+ "from camas import Claude\n"
		+ "_ = Config(default_task=check, agent=Claude(fix=Task(('python', '-c', 'pass'))))\n"
	)
	monkeypatch.setattr("sys.stdin", io.StringIO(_stop_event("p-1", stop_hook_active=True)))
	assert serve.gate_cli(["--nudge"]) == 0
	assert settled == []
	monkeypatch.setattr("sys.stdin", io.StringIO(_stop_event("p-1")))
	assert serve.gate_cli(["--nudge"]) == 2
	assert [event.prompt_id for event in settled] == ["p-1"]
	capsys.readouterr()
	assert serve.gate_cli(["--paths", "sample.py"]) == 2
	assert len(settled) == 1


def test_gate_cli_nudge_load_error_exits_zero(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	monkeypatch.chdir(tmp_path)
	(tmp_path / "tasks.py").write_text("raise ValueError('boom')\n")
	assert serve.gate_cli(["--nudge"]) == 0
	assert "cannot load" in capsys.readouterr().err


def test_gate_cli_nudge_wakes_at_most_once_per_prompt(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	_chdir_project(tmp_path, monkeypatch, "FIXME")
	(tmp_path / "sample.py").write_text("FIXME\n")
	marker_dir = tmp_path / "markers"
	marker_dir.mkdir()
	monkeypatch.setattr("camas.mcp.serve.tempfile.gettempdir", lambda: str(marker_dir))
	monkeypatch.setattr("sys.stdin", io.StringIO(_stop_event("p-1")))
	assert serve.gate_cli(["--nudge"]) == 2
	assert "camas-lint-fixer-haiku" in capsys.readouterr().err
	monkeypatch.setattr("sys.stdin", io.StringIO(_stop_event("p-1")))
	assert serve.gate_cli(["--nudge"]) == 0
	assert capsys.readouterr().err == ""
	monkeypatch.setattr("sys.stdin", io.StringIO(_stop_event("p-2")))
	assert serve.gate_cli(["--nudge"]) == 2
	assert "camas-lint-fixer-haiku" in capsys.readouterr().err


def test_gate_cli_nudge_honors_stop_hook_active(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	_chdir_project(tmp_path, monkeypatch, "FIXME")
	(tmp_path / "sample.py").write_text("FIXME\n")
	marker_dir = tmp_path / "markers"
	marker_dir.mkdir()
	monkeypatch.setattr("camas.mcp.serve.tempfile.gettempdir", lambda: str(marker_dir))
	monkeypatch.setattr("sys.stdin", io.StringIO(_stop_event("p-1", stop_hook_active=True)))
	assert serve.gate_cli(["--nudge"]) == 0
	assert capsys.readouterr().err == ""


def test_gate_cli_nudge_does_nothing_while_a_subagent_shares_the_checkout(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	_chdir_project(tmp_path, monkeypatch, "FIXME")
	(tmp_path / "sample.py").write_text("FIXME\n")
	event = _stop_event(
		"p-1", background_tasks=[{"id": "a1", "type": "subagent", "status": "running"}]
	)
	monkeypatch.setattr("sys.stdin", io.StringIO(event))
	assert serve.gate_cli(["--nudge"]) == 0
	assert capsys.readouterr().err == ""
	monkeypatch.setattr("sys.stdin", io.StringIO(event))
	assert serve.gate_cli([]) == 2


def test_gate_cli_nudge_gives_up_when_its_turn_never_comes(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	_chdir_project(tmp_path, monkeypatch, "FIXME")
	monkeypatch.setattr(serve, "SETTLE_WAIT_S", 0.01)
	(tmp_path / "sample.py").write_text("FIXME\n")
	with exclusive(f"nudge {tmp_path.resolve()}") as held:
		assert held
		assert serve.gate_cli(["--paths", "sample.py", "--nudge"]) == 0
		assert capsys.readouterr().err == ""
	assert serve.gate_cli(["--paths", "sample.py", "--nudge"]) == 2


def test_gate_cli_nudge_invalid_utf8_marker_allows_nudge(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	"""A marker with invalid UTF-8 bytes (UnicodeDecodeError, a ValueError) must not crash — it
	reads as unreadable, so one nudge is still allowed."""
	_chdir_project(tmp_path, monkeypatch, "FIXME")
	(tmp_path / "sample.py").write_text("FIXME\n")
	marker_dir = tmp_path / "markers"
	marker_dir.mkdir()
	monkeypatch.setattr("camas.mcp.serve.tempfile.gettempdir", lambda: str(marker_dir))
	monkeypatch.setattr("sys.stdin", io.StringIO(_stop_event("p-1")))
	assert serve.gate_cli(["--nudge"]) == 2
	capsys.readouterr()
	(marker,) = marker_dir.glob(f"{serve.NUDGE_MARKER_PREFIX}*")
	marker.write_bytes(b"\xff\xfe")
	monkeypatch.setattr("sys.stdin", io.StringIO(_stop_event("p-1")))
	assert serve.gate_cli(["--nudge"]) == 2
	assert "camas-lint-fixer-haiku" in capsys.readouterr().err


def test_gate_cli_nudge_empty_session_id_writes_no_shared_marker(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	"""An empty session_id is treated like None: the nudge fires but no marker is written, so
	sessions never share one."""
	_chdir_project(tmp_path, monkeypatch, "FIXME")
	(tmp_path / "sample.py").write_text("FIXME\n")
	marker_dir = tmp_path / "markers"
	marker_dir.mkdir()
	monkeypatch.setattr("camas.mcp.serve.tempfile.gettempdir", lambda: str(marker_dir))
	monkeypatch.setattr(
		"sys.stdin",
		io.StringIO(json.dumps({"session_id": "", "prompt_id": "p-1", "hook_event_name": "Stop"})),
	)
	assert serve.gate_cli(["--nudge"]) == 2
	assert "camas-lint-fixer-haiku" in capsys.readouterr().err
	assert not list(marker_dir.glob(f"{serve.NUDGE_MARKER_PREFIX}*"))


def test_prune_stale_nudge_markers_removes_only_stale(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	monkeypatch.setattr("camas.mcp.serve.tempfile.gettempdir", lambda: str(tmp_path))
	stale = tmp_path / f"{serve.NUDGE_MARKER_PREFIX}stale"
	fresh = tmp_path / f"{serve.NUDGE_MARKER_PREFIX}fresh"
	stale.write_text("p-old")
	fresh.write_text("p-new")
	old = time.time() - 7200.0
	os.utime(stale, (old, old))
	serve.prune_stale_nudge_markers()
	assert not stale.exists()
	assert fresh.exists()


def test_record_nudge_prunes_stale_markers_while_writing(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	monkeypatch.setattr("camas.mcp.serve.tempfile.gettempdir", lambda: str(tmp_path))
	stale = tmp_path / f"{serve.NUDGE_MARKER_PREFIX}stale"
	stale.write_text("p-old")
	old = time.time() - 7200.0
	os.utime(stale, (old, old))
	event = HookEvent(changed=None, session_id="s-9", prompt_id="p-1", stop_hook_active=False)
	serve.record_nudge(event)
	assert not stale.exists()
	(fresh,) = tuple(tmp_path.glob(f"{serve.NUDGE_MARKER_PREFIX}*"))
	assert fresh.read_text(encoding="utf-8") == "p-1"


def test_nudge_text_without_diagnostics() -> None:
	resp = wire.GateResponse(
		decision="block",
		residual_class="needs_reasoning",
		rerun=wire.GateRerun(root="."),
	)
	text = serve.nudge_text(resp)
	assert "not green" in text
	assert "camas-lint-fixer-haiku" in text
	assert "camas-test-fixer" in text
	assert "Residual (failing checks):" not in text


def test_gate_cli_reads_stdin_event(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	_chdir_project(tmp_path, monkeypatch, "FIXME")
	(tmp_path / "sample.py").write_text("FIXME\n")
	event = json.dumps({"tool_calls": [{"tool_input": {"file_path": str(tmp_path / "sample.py")}}]})
	monkeypatch.setattr("sys.stdin", io.StringIO(event))
	assert serve.gate_cli([]) == 2
	assert json.loads(capsys.readouterr().out)["rerun"]["paths"] == ["sample.py"]


def test_gate_cli_no_check_node_errors(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	monkeypatch.chdir(tmp_path)
	assert serve.gate_cli([]) == 2
	assert "no check node" in capsys.readouterr().err


@pytest.mark.parametrize(("flags", "code"), [((), 2), (("--nudge", "--nudge-exit", "3"), 0)])
def test_gate_cli_refuses_a_root_that_is_not_a_directory(
	tmp_path: Path, capsys: pytest.CaptureFixture[str], flags: tuple[str, ...], code: int
) -> None:
	root = tmp_path / "missing"
	assert serve.gate_cli(["--root", str(root), *flags]) == code
	captured = capsys.readouterr()
	assert captured.out == ""
	assert captured.err == f"camas mcp gate: --root {root}: not a directory\n"


def test_gate_cli_load_error(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	monkeypatch.chdir(tmp_path)
	(tmp_path / "tasks.py").write_text("raise ValueError('boom')\n")
	assert serve.gate_cli([]) == 2
	assert "cannot load" in capsys.readouterr().err


def test_gate_cli_load_error_skew_hints_cli_fallback(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	monkeypatch.chdir(tmp_path)
	(tmp_path / "tasks.py").write_text(
		"# /// script\n# dependencies = [\"camas==999.0.0\"]\n# ///\nraise ValueError('boom')\n"
	)
	assert serve.gate_cli([]) == 2
	err = capsys.readouterr().err
	assert "cannot load" in err
	assert "does not satisfy tasks.py pin camas==999.0.0" in err
	assert "uv run tasks.py" in err


def test_gate_cli_unknown_task_errors(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	_chdir_project(tmp_path, monkeypatch, "FIXME")
	assert serve.gate_cli(["nope"]) == 2
	assert "no task named 'nope'" in capsys.readouterr().err


def test_gate_text_marks_truncated_diagnostic() -> None:
	resp = wire.GateResponse(
		decision="block",
		residual_class="needs_reasoning",
		diagnostics=(
			wire.AgentEnvelope(
				name="lint",
				exit_code=1,
				output_kind="raw",
				payload="x",
				truncated=True,
				output="why",
				log="/l/lint.log",
			),
		),
		rerun=wire.GateRerun(root="."),
	)
	text = serve.gate_text(resp)
	assert "    … truncated\n    output:\n      why\n    full log: /l/lint.log" in text
	assert "Re-gate this scope" in text


def test_event_from_stdin_extracts_edited_files(monkeypatch: pytest.MonkeyPatch) -> None:
	event = json.dumps(
		{
			"tool_calls": [
				{"tool_input": {"file_path": "a.py"}},
				{"tool_input": {"file_path": "a.py"}},
				{"tool_input": {"path": "b.py"}},
				{"tool_input": {}},
				"not-a-dict",
			]
		}
	)
	monkeypatch.setattr("sys.stdin", io.StringIO(event))
	assert event_from_stdin().changed == ("a.py", "b.py")


def test_event_from_stdin_tty_carries_no_batch(monkeypatch: pytest.MonkeyPatch) -> None:
	class _Tty(io.StringIO):
		def isatty(self) -> bool:
			return True

	monkeypatch.setattr("sys.stdin", _Tty("x"))
	assert event_from_stdin().changed is None


def test_event_from_stdin_empty_carries_no_batch(monkeypatch: pytest.MonkeyPatch) -> None:
	monkeypatch.setattr("sys.stdin", io.StringIO("  "))
	assert event_from_stdin().changed is None


def test_event_from_stdin_bad_json_carries_no_batch(monkeypatch: pytest.MonkeyPatch) -> None:
	monkeypatch.setattr("sys.stdin", io.StringIO("not json"))
	assert event_from_stdin().changed is None


def test_event_from_stdin_dict_without_tool_calls_carries_no_batch(
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps({"foo": "bar"})))
	assert event_from_stdin().changed is None


def test_event_from_stdin_non_dict_event_carries_no_batch(monkeypatch: pytest.MonkeyPatch) -> None:
	monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps([1, 2])))
	assert event_from_stdin().changed is None


def test_gate_cli_dry_run_shows_plan(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	_chdir_project(tmp_path, monkeypatch, "FIXME")
	(tmp_path / "sample.py").write_text("ok = 1\n")
	assert serve.gate_cli(["--paths", "sample.py", "--dry-run"]) == 0
	out = capsys.readouterr().out
	assert "Dry run" in out
	assert "check" in out


def test_gate_cli_dry_run_no_match(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	write_files(tmp_path, "unrelated.txt")
	monkeypatch.chdir(tmp_path)
	(tmp_path / "tasks.py").write_text(
		"from camas import Config, Task\n"
		'check = Task("echo scope-miss {paths}", name="check", paths="src")\n'
		"_ = Config(default_task=check)\n"
	)
	assert serve.gate_cli(["--paths", "unrelated.txt", "--dry-run"]) == 0
	assert "No task leaf covers unrelated.txt — nothing to run." in capsys.readouterr().out


_BUDGET_TASKS = (
	"from camas import Config, Parallel, Task\n"
	'fast = Task("python --version", name="fast")\n'
	'slow = Task("python --version", name="slow")\n'
	'check = Parallel(fast, slow, name="check")\n'
	"_ = Config(default_task=check)\n"
)


def test_gate_cli_dry_run_under_excludes_over_budget_leaf(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	write_files(tmp_path, "sample.py")
	monkeypatch.chdir(tmp_path)
	(tmp_path / "tasks.py").write_text(_BUDGET_TASKS)
	camas_dir = tmp_path / ".camas"
	camas_dir.mkdir()
	timings.record(
		camas_dir,
		[Observation(CacheKey("fast", 0), 0.5, True), Observation(CacheKey("slow", 0), 99.0, True)],
	)
	assert serve.gate_cli(["--paths", "sample.py", "--under", "5", "--dry-run"]) == 0
	headline, _, preview = capsys.readouterr().out.partition("Dry run")
	assert "fast" in preview
	assert "slow" not in preview
	assert "excluded 1 over budget" in headline
	assert "slow" in headline


def test_gate_cli_under_ignores_a_whole_tree_estimate(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	"""#224: a whole-tree observation is not an estimate of a one-file gate. ``slow`` costing 99s
	over the tree must not exclude it from a scoped run, where it is cheap — it is unmeasured *at
	this scope*, so it runs and gets measured.
	"""
	write_files(tmp_path, "sample.py")
	monkeypatch.chdir(tmp_path)
	(tmp_path / "tasks.py").write_text(
		"from camas import Config, Task\n"
		'check = Task("python --version {paths}", name="slow", paths=".")\n'
		"_ = Config(default_task=check)\n"
	)
	camas_dir = tmp_path / ".camas"
	camas_dir.mkdir()
	timings.record(camas_dir, [Observation(CacheKey("slow", 0), 99.0, True)])
	assert serve.gate_cli(["--paths", "sample.py", "--under", "5", "--dry-run"]) == 0
	headline, _, preview = capsys.readouterr().out.partition("Dry run")
	assert "slow" in preview
	assert "excluded 0 over budget" in headline


def test_gate_cli_dry_run_under_all_over_budget(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	write_files(tmp_path, "sample.py")
	monkeypatch.chdir(tmp_path)
	(tmp_path / "tasks.py").write_text(
		"from camas import Config, Task\n"
		'check = Task("python --version", name="only")\n'
		"_ = Config(default_task=check)\n"
	)
	camas_dir = tmp_path / ".camas"
	camas_dir.mkdir()
	timings.record(camas_dir, [Observation(CacheKey("only", 0), 99.0, True)])
	assert serve.gate_cli(["--paths", "sample.py", "--under", "5", "--dry-run"]) == 0
	out = capsys.readouterr().out
	assert "All leaves exceed the budget — nothing to run." in out
	assert "excluded 1 over budget" in out
	assert "only" in out


def test_gate_cli_dry_run_under_coverage_emptied_blames_the_paths_not_the_budget(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	"""Scoping is what emptied the planned tree — the preview says no leaf covers the paths,
	not that the budget dropped the last runnable leaf, and the census agrees."""
	write_files(tmp_path, "docs/x.md")
	monkeypatch.chdir(tmp_path)
	(tmp_path / "tasks.py").write_text(
		"from camas import Config, Task\n"
		'check = Task("echo hi {paths}", name="check", paths="src")\n'
		"_ = Config(default_task=check)\n"
	)
	assert serve.gate_cli(["--paths", "docs/x.md", "--under", "5", "--dry-run"]) == 0
	out = capsys.readouterr().out
	assert "No task leaf covers docs/x.md — nothing to run." in out
	assert "not covered by the changed paths: check" in out
	assert "budget dropped" not in out


def test_gate_cli_dry_run_under_previews_the_dropped_plan(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	write_files(tmp_path, "sample.py")
	monkeypatch.chdir(tmp_path)
	(tmp_path / "tasks.py").write_text(
		"from camas import Config, Pipe, Task\n"
		"gen = Task('python --version', name='gen')\n"
		"sarif = Task('echo sarif {paths}', name='sarif', paths='docs')\n"
		"_ = Config(default_task=Pipe(gen, sarif, name='check'))\n"
	)
	camas_dir = tmp_path / ".camas"
	camas_dir.mkdir()
	timings.record(camas_dir, [Observation(CacheKey("gen", 0), 9.0, True)])
	assert serve.gate_cli(["--paths", "sample.py", "--under", "5", "--dry-run"]) == 0
	out = capsys.readouterr().out
	assert (
		"The budget dropped the last runnable leaf for the changed paths — nothing to run." in out
	)


_ALWAYS_FAILS_TASKS = (
	"from camas import Config, Parallel, Task\n"
	'ok = Task("python --version", name="ok")\n'
	'always_fails = Task("python -c \\"raise SystemExit(1)\\"", name="always_fails")\n'
	'check = Parallel(ok, always_fails, name="check")\n'
	"_ = Config(default_task=check)\n"
)


def test_gate_cli_records_so_a_persistent_failure_becomes_budgetable(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	"""#218 end to end, through the command the ``Stop`` hook actually installs. The gate recorded
	nothing, so its leaves stayed unmeasured; an unmeasured leaf runs, so the one that always fails
	blocked every single turn and no amount of gating could ever warm it out. Now the first run
	measures it and the second can budget it out — the gate goes from blocking to green with no
	change to the tree.
	"""
	write_files(tmp_path, "sample.py")
	monkeypatch.chdir(tmp_path)
	(tmp_path / "tasks.py").write_text(_ALWAYS_FAILS_TASKS)
	timings.ensure_camas_dir(tmp_path / ".camas")
	assert serve.gate_cli(["--paths", "sample.py", "--under", "0.001"]) == 2
	assert timings.load(tmp_path / ".camas")[CacheKey("always_fails", 0)].samples == 1
	assert serve.gate_cli(["--paths", "sample.py", "--under", "0.001"]) == 0


def test_gate_cli_records_nothing_when_no_leaf_ran(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	write_files(tmp_path, "unrelated.txt")
	monkeypatch.chdir(tmp_path)
	(tmp_path / "tasks.py").write_text(
		"from camas import Config, Task\n"
		'check = Task("echo scope-miss {paths}", name="check", paths="src")\n'
		"_ = Config(default_task=check)\n"
	)
	timings.ensure_camas_dir(tmp_path / ".camas")
	assert serve.gate_cli(["--paths", "unrelated.txt"]) == 0
	assert timings.load(tmp_path / ".camas") == {}


def test_gate_cli_paths_all_outside_the_repo_run_nothing(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	"""Paths that all normalize away are not the same as passing none. Treated as none, the Stop-hook
	gate would run the whole tree over an edit outside the repo — the opposite of what it was scoped
	for — and nothing it checks changed, so it is green.
	"""
	monkeypatch.chdir(tmp_path)
	(tmp_path / "tasks.py").write_text(_BUDGET_TASKS)
	timings.ensure_camas_dir(tmp_path / ".camas")
	assert serve.gate_cli(["--paths", __file__]) == 0
	assert f"No task leaf covers {__file__} — nothing to run." in capsys.readouterr().out
	assert timings.load(tmp_path / ".camas") == {}


def test_gate_cli_missing_path_is_an_error_but_never_a_nudge(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	_chdir_project(tmp_path, monkeypatch, "FIXME")
	assert serve.gate_cli(["--paths", "typo"]) == 2
	assert "camas mcp gate: --paths: no such file or folder" in capsys.readouterr().err
	assert serve.gate_cli(["--paths", "typo", "--nudge"]) == 0


def test_a_file_that_an_agent_edited_and_deleted_does_not_block(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	monkeypatch.chdir(tmp_path)
	(tmp_path / "tasks.py").write_text(
		"from camas import Config, Task\n"
		'check = Task(("python", "-c", "raise SystemExit(1)", "{paths}"))\n'
		"_ = Config(default_task=check)\n"
	)
	outside = str(tmp_path.parent / "gone.py")
	event = {"tool_calls": [{"tool_input": {"file_path": path}} for path in ("gone.py", outside)]}
	monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(event)))
	assert serve.gate_cli([]) == 0
	assert "No task leaf covers gone.py" in json.loads(capsys.readouterr().out)["nothing_ran"]


def test_the_rerun_of_a_hook_event_names_only_what_the_rerun_accepts(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	_chdir_project(tmp_path, monkeypatch, "FIXME")
	(tmp_path / "sample.py").write_text("FIXME")
	write_files(tmp_path, "known.py")
	track_files(tmp_path, "known.py")
	(tmp_path / "known.py").unlink()
	event = {"tool_calls": [{"tool_input": {"file_path": path}} for path in ("a.py", "known.py")]}
	monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(event)))
	assert serve.gate_cli([]) == 2
	assert json.loads(capsys.readouterr().out)["rerun"]["paths"] == ["known.py"]


def test_an_event_whose_only_file_is_gone_and_unknown_to_git_has_no_rerun(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	_chdir_project(tmp_path, monkeypatch, "FIXME")
	(tmp_path / "sample.py").write_text("FIXME")
	event = {"tool_calls": [{"tool_input": {"file_path": "a.py"}}]}
	monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(event)))
	assert serve.gate_cli([]) == 2
	printed = capsys.readouterr()
	assert json.loads(printed.out)["rerun"] is None
	assert "Re-gate" not in printed.err


def test_the_rerun_does_not_ask_git_again_about_typed_paths(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	_chdir_project(tmp_path, monkeypatch, "FIXME")
	(tmp_path / "sample.py").write_text("FIXME")
	write_files(tmp_path, "gone.py")
	track_files(tmp_path, "gone.py")
	(tmp_path / "gone.py").unlink()
	monkeypatch.setattr(serve, "deleted_files", None)
	assert serve.gate_cli(["--paths", "gone.py"]) == 2
	assert json.loads(capsys.readouterr().out)["rerun"]["paths"] == ["gone.py"]


@pytest.mark.skipif(sys.platform != "linux", reason="other systems refuse the name")
def test_the_gate_reports_a_name_that_is_not_text(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	_chdir_project(tmp_path, monkeypatch, "FIXME")
	write_files(tmp_path, "caf\udce9.py")
	(tmp_path / "sample.py").write_text("FIXME")
	monkeypatch.setattr("sys.stderr", io.StringIO())
	assert serve.gate_cli(["--paths", "caf\udce9.py"]) == 2
	assert json.loads(capsys.readouterr().out)["rerun"]["paths"] == ["caf?.py"]
