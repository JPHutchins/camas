# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import io
import json
from inspect import signature
from typing import TYPE_CHECKING, Any

import pytest

from camas import Config, Parallel, Pipe, Sequential, Task
from camas.core import timings
from camas.core.color import WHITE
from camas.core.completion import RunResult
from camas.core.execution import run
from camas.core.hook_event import settled_marker
from camas.main.dispatch import dispatch, fix_cli, mcp_cli_hint, print_interrupt_banner, run_under
from camas.main.state import LoadOk

from ..repositories import write_files

if TYPE_CHECKING:
	from collections.abc import Mapping
	from pathlib import Path

	from camas.v0.effect import Effect
	from camas.v0.task import TaskNode


@pytest.fixture(autouse=True)
def no_ambient_project(monkeypatch: pytest.MonkeyPatch) -> None:
	for name in ("CAMAS_PROJECT_DIR", "CLAUDE_PROJECT_DIR"):
		monkeypatch.delenv(name, raising=False)


def _state(tasks: Mapping[str, TaskNode], config: Config | None = None) -> LoadOk:
	loaded: dict[str, TaskNode] = dict(tasks)
	effects: dict[str, type[Effect[Any]]] = {}
	return LoadOk(tasks=loaded, source=None, scope_effects=effects, config=config)


def test_print_task_help_with_axes(capsys: pytest.CaptureFixture[str]) -> None:
	task = Parallel(Task("echo {PY}"), matrix={"PY": ("3.12", "3.13")})
	with pytest.raises(SystemExit, match="0"):
		dispatch(_state({"check": task}), ["check", "--help"])
	out = capsys.readouterr().out
	assert "Matrix axes" in out
	assert "--PY" in out


def test_print_task_help_shows_help_text(capsys: pytest.CaptureFixture[str]) -> None:
	task = Parallel(Task("a"), Task("b"), help="Run two things side-by-side")
	with pytest.raises(SystemExit, match="0"):
		dispatch(_state({"both": task}), ["both", "--help"])
	out = capsys.readouterr().out
	assert "Run two things side-by-side" in out
	idx_help = out.index("Run two things side-by-side")
	idx_runs = out.index("runs the 'both' task")
	assert idx_help < idx_runs


def test_dispatch_per_axis_flag_overrides(capsys: pytest.CaptureFixture[str]) -> None:
	task = Parallel(Task("echo {PY}"), matrix={"PY": ("3.12", "3.13")})
	with pytest.raises(SystemExit, match="0"):
		dispatch(_state({"check": task}), ["--dry-run", "check", "--PY", "3.13"])
	out = capsys.readouterr().out
	assert "[PY=3.13]" in out
	assert "[PY=3.12]" not in out


def test_dispatch_matrix_flag_overrides(capsys: pytest.CaptureFixture[str]) -> None:
	task = Parallel(Task("echo {PY}"), matrix={"PY": ("3.12", "3.13")})
	with pytest.raises(SystemExit, match="0"):
		dispatch(_state({"check": task}), ["--dry-run", "check", "--matrix", "PY=3.13"])
	out = capsys.readouterr().out
	assert "[PY=3.13]" in out
	assert "[PY=3.12]" not in out


def test_dispatch_unfilled_required_axis_errors(capsys: pytest.CaptureFixture[str]) -> None:
	task = Parallel(Task("echo {PY}"), matrix={"PY": ()})
	with pytest.raises(SystemExit, match="2"):
		dispatch(_state({"build": task}), ["build"])
	err = capsys.readouterr().err
	assert "matrix axis 'PY' is required but unset" in err
	assert "--PY VALUE" in err


def test_dispatch_reserved_required_axis_hints_matrix_flag(
	capsys: pytest.CaptureFixture[str],
) -> None:
	task = Sequential(Task("echo {jobs}"), matrix={"jobs": ()})
	with pytest.raises(SystemExit, match="2"):
		dispatch(_state({"build": task}), ["build"])
	err = capsys.readouterr().err
	assert "matrix axis 'jobs' is required but unset" in err
	assert "--matrix jobs=VALUE" in err


def test_dispatch_required_axis_filled_by_override_runs(capsys: pytest.CaptureFixture[str]) -> None:
	task = Parallel(Task("echo {PY}"), matrix={"PY": ()})
	with pytest.raises(SystemExit, match="0"):
		dispatch(_state({"build": task}), ["--dry-run", "build", "--PY", "3.13"])
	assert "[PY=3.13]" in capsys.readouterr().out


def test_dispatch_required_axis_errors_before_dry_run(capsys: pytest.CaptureFixture[str]) -> None:
	task = Parallel(Task("echo {PY}"), matrix={"PY": ()})
	with pytest.raises(SystemExit, match="2"):
		dispatch(_state({"build": task}), ["--dry-run", "build"])
	assert "required but unset" in capsys.readouterr().err


def test_dispatch_github_matrix_empty_axis_still_errors(capsys: pytest.CaptureFixture[str]) -> None:
	task = Parallel(Task("echo {PY}"), matrix={"PY": ()})
	with pytest.raises(SystemExit, match="2"):
		dispatch(_state({"build": task}), ["build", "--github-matrix"])
	assert "no values" in capsys.readouterr().err


def test_dispatch_matrix_flag_bad_syntax_errors(capsys: pytest.CaptureFixture[str]) -> None:
	task = Parallel(Task("echo {PY}"), matrix={"PY": ("3.12",)})
	with pytest.raises(SystemExit, match="2"):
		dispatch(_state({"check": task}), ["check", "--matrix", "noequals"])
	assert "--matrix expects KEY=VAL" in capsys.readouterr().err


def test_dispatch_per_axis_flag_empty_value_errors(capsys: pytest.CaptureFixture[str]) -> None:
	task = Parallel(Task("echo {PY}"), matrix={"PY": ("3.12",)})
	with pytest.raises(SystemExit, match="2"):
		dispatch(_state({"check": task}), ["check", "--PY", ""])
	assert "--PY" in capsys.readouterr().err


def test_dispatch_matrix_unknown_axis_errors(capsys: pytest.CaptureFixture[str]) -> None:
	task = Parallel(Task("echo {PY}"), matrix={"PY": ("3.12",)})
	with pytest.raises(SystemExit, match="2"):
		dispatch(_state({"check": task}), ["check", "--matrix", "XX=1"])
	assert "unknown matrix axis" in capsys.readouterr().err


def test_dispatch_skips_reserved_axis_name_for_auto_flag(
	capsys: pytest.CaptureFixture[str],
) -> None:
	task = Parallel(Task("echo {matrix}"), matrix={"matrix": ("a", "b")})
	with pytest.raises(SystemExit, match="0"):
		dispatch(_state({"check": task}), ["--dry-run", "check", "--matrix", "matrix=b"])
	out = capsys.readouterr().out
	assert "[matrix=b]" in out
	assert "[matrix=a]" not in out


def test_dispatch_jobs_runs_to_completion() -> None:
	task = Task(("python", "-c", "print('hi')"))
	with pytest.raises(SystemExit, match="0"):
		dispatch(_state({"go": task}), ["go", "--jobs", "1", "--effects", "()"])


def test_dispatch_bad_camas_jobs_errors(
	monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	monkeypatch.setenv("CAMAS_JOBS", "nope")
	with pytest.raises(SystemExit, match="2"):
		dispatch(_state({"go": Task(("python", "-c", "pass"))}), ["go", "--effects", "()"])
	assert "CAMAS_JOBS" in capsys.readouterr().err


def test_bare_runs_default_task_locally(
	monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
	config = Config(default_task=Task("echo DEFAULT", name="default"))
	with pytest.raises(SystemExit, match="0"):
		dispatch(_state({}, config), ["--dry-run"])
	assert "echo DEFAULT" in capsys.readouterr().out


def test_bare_runs_github_task_under_actions(
	monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	monkeypatch.setenv("GITHUB_ACTIONS", "true")
	config = Config(default_task=Task("echo DEFAULT"), github_task=Task("echo GH"))
	with pytest.raises(SystemExit, match="0"):
		dispatch(_state({}, config), ["--dry-run"])
	out = capsys.readouterr().out
	assert "echo GH" in out
	assert "echo DEFAULT" not in out


def test_bare_github_falls_back_to_default(
	monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	monkeypatch.setenv("GITHUB_ACTIONS", "true")
	config = Config(default_task=Task("echo DEFAULT"))
	with pytest.raises(SystemExit, match="0"):
		dispatch(_state({}, config), ["--dry-run"])
	assert "echo DEFAULT" in capsys.readouterr().out


def test_bare_no_config_prints_help_and_errors(
	monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
	with pytest.raises(SystemExit, match="2"):
		dispatch(_state({"lint": Task("ruff check .")}), [])
	captured = capsys.readouterr()
	assert "task or expression is required" in captured.err
	assert "Reference:" in captured.out


def test_bare_default_runs_to_completion(monkeypatch: pytest.MonkeyPatch) -> None:
	monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
	config = Config(default_task=Task(("python", "-c", "pass")))
	with pytest.raises(SystemExit, match="0"):
		dispatch(_state({}, config), ["--effects", "()"])


def test_bare_default_task_matrix_override(
	monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
	config = Config(default_task=Parallel(Task("echo {PY}"), matrix={"PY": ("3.12", "3.13")}))
	with pytest.raises(SystemExit, match="0"):
		dispatch(_state({}, config), ["--dry-run", "--matrix", "PY=3.13"])
	out = capsys.readouterr().out
	assert "[PY=3.13]" in out
	assert "[PY=3.12]" not in out


def test_bare_default_task_per_axis_flag_override(
	monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
	config = Config(default_task=Parallel(Task("echo {PY}"), matrix={"PY": ("3.12", "3.13")}))
	with pytest.raises(SystemExit, match="0"):
		dispatch(_state({}, config), ["--dry-run", "--PY", "3.13"])
	out = capsys.readouterr().out
	assert "[PY=3.13]" in out
	assert "[PY=3.12]" not in out


def test_interrupt_banner_colored(
	capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
	monkeypatch.setattr("camas.core.render.color_on", lambda: True)
	print_interrupt_banner(4)
	out = capsys.readouterr().out
	assert "Ctrl-C (4) received - exiting" in out
	assert WHITE in out


def test_interrupted_run_prints_banner_and_exits_130(
	capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
	async def fake_run(
		task: TaskNode,
		effects: object = (),
		jobs: object = None,
		base: object = None,
		leaf_color: bool = True,
		identities: object = None,
	) -> RunResult:
		return RunResult(returncode=130, results=(), elapsed=0.0, interrupt_count=3)

	monkeypatch.setattr("camas.main.dispatch.run", fake_run)
	with pytest.raises(SystemExit, match="130"):
		dispatch(_state({}, Config(default_task=Task("true"))), [])
	assert "Ctrl-C (3) received - exiting" in capsys.readouterr().out


def test_camas_hook_runs_its_task_at_the_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
	"""`git commit` runs it there, so its task stays in reach of Ctrl-C."""
	asked: list[dict[str, object]] = []

	async def fake_run(task: TaskNode, **asked_for: object) -> RunResult:
		asked.append(asked_for)
		return RunResult(returncode=0, results=(), elapsed=0.0, interrupt_count=0)

	monkeypatch.setattr("camas.main.dispatch.run", fake_run)
	with pytest.raises(SystemExit, match="0"):
		dispatch(_state({"check": Task("true")}), ["hook", "check"])
	assert [
		asked_for.get("interactive", signature(run).parameters["interactive"].default)
		for asked_for in asked
	] == [True]


def test_dispatch_under_no_timings_runs_untimed(capsys: pytest.CaptureFixture[str]) -> None:
	noop = ("python", "-c", "pass")
	with pytest.raises(SystemExit, match="0"):
		dispatch(
			_state({"check": Parallel(Task(noop, name="a"), Task(noop, name="b"))}),
			["check", "--under", "1s"],
		)
	out = capsys.readouterr().out
	assert "2 unmeasured" in out


def test_dispatch_under_rejects_passthrough(capsys: pytest.CaptureFixture[str]) -> None:
	with pytest.raises(SystemExit, match="2"):
		dispatch(_state({"t": Task("pytest", name="t")}), ["t", "--under", "1s", "--", "-v"])
	assert "passthrough args cannot be combined with --under" in capsys.readouterr().err


def test_dispatch_under_bad_jobs_env_errors(
	monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	monkeypatch.setenv("CAMAS_JOBS", "nope")
	with pytest.raises(SystemExit, match="2"):
		dispatch(_state({"t": Task("echo", name="t")}), ["t", "--under", "1s"])
	assert "CAMAS_JOBS" in capsys.readouterr().err


def _camas_with_timings(tmp_path: Path, leaves: list[tuple[str, float]]) -> Path:
	camas = tmp_path / ".camas"
	camas.mkdir()
	timings.record(
		camas, [timings.Observation(timings.CacheKey(label, 0), s, True) for label, s in leaves]
	)
	return camas


def test_run_under_dry_run_shows_plan(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
	camas = _camas_with_timings(tmp_path, [("fmt", 0.1), ("lint", 0.2), ("slow", 9.0)])
	source = Sequential(
		Task("echo fmt", name="fmt", mutates=True),
		Parallel(Task("echo lint", name="lint"), Task("echo slow", name="slow")),
	)
	code = run_under(
		source,
		1.0,
		changed=(),
		camas_dir=camas,
		effects=(),
		jobs=None,
		dry_run=True,
		passthrough=(),
	)
	assert code == 0
	out = capsys.readouterr().out
	assert "running 2 leaf(s)" in out
	assert "over budget: slow ~9.00s" in out


def test_run_under_executes_selected(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
	camas = _camas_with_timings(tmp_path, [("a", 0.1)])
	source = Parallel(
		Task(("python", "-c", "print('a')"), name="a"),
		Task(("python", "-c", "print('b')"), name="b"),
	)
	code = run_under(
		source,
		1.0,
		changed=(),
		camas_dir=camas,
		effects=(),
		jobs=None,
		dry_run=False,
		passthrough=(),
	)
	assert code == 0
	assert "unmeasured (running to record an estimate): b" in capsys.readouterr().out


def test_run_under_all_over_budget_runs_nothing(
	tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
	camas = _camas_with_timings(tmp_path, [("slow", 9.0)])
	code = run_under(
		Parallel(Task("echo slow", name="slow")),
		0.5,
		changed=(),
		camas_dir=camas,
		effects=(),
		jobs=None,
		dry_run=False,
		passthrough=(),
	)
	assert code == 0
	assert "All leaves exceed the budget — nothing to run." in capsys.readouterr().out


_TIDY = (
	"from camas import Claude, Config, Task\n"
	'tidy = Task(("python", "-c", "import pathlib; pathlib.Path(\'fixed.txt\').write_text(\'done\')", "{{paths}}"),'
	' name="tidy", mutates=True, paths={scope!r})\n'
	"_ = Config(agent=Claude(fix=tidy))\n"
)


_COLOR_PROBE = Task(
	(
		"python",
		"-c",
		"import os,sys; sys.exit(1 if {'FORCE_COLOR', 'CLICOLOR_FORCE'} & set(os.environ) else 0)",
	),
	name="probe",
)


def test_dispatch_passes_config_leaf_color_through_to_the_leaf_env(unforced_color: None) -> None:
	"""``Config(leaf_color=False)`` has to reach the executor, not merely parse."""
	with pytest.raises(SystemExit, match="1"):
		dispatch(_state({"probe": _COLOR_PROBE}, Config(default_effects=())), ["probe"])
	with pytest.raises(SystemExit, match="0"):
		dispatch(
			_state({"probe": _COLOR_PROBE}, Config(default_effects=(), leaf_color=False)), ["probe"]
		)


_TIDY_FAILING = (
	"from camas import Claude, Config, Task\n"
	'tidy = Task(("python", "-c", "import pathlib, sys; pathlib.Path(\'fixed.txt\').write_text(\'done\'); sys.exit(2)", "{{paths}}"),'
	' name="tidy", mutates=True, paths={scope!r})\n'
	"_ = Config(agent=Claude(fix=tidy))\n"
)


def test_fix_cli_resolves_registered_fix_by_reference(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	write_files(tmp_path, "x.py")
	(tmp_path / "tasks.py").write_text(_TIDY.format(scope="."))
	monkeypatch.chdir(tmp_path)
	assert fix_cli(["--paths", "x.py"]) == 0
	assert (tmp_path / "fixed.txt").read_text() == "done"


def test_fix_cli_always_exits_zero_even_when_the_fix_node_fails(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	write_files(tmp_path, "x.py")
	(tmp_path / "tasks.py").write_text(_TIDY_FAILING.format(scope="."))
	monkeypatch.chdir(tmp_path)
	assert fix_cli(["--paths", "x.py"]) == 0
	assert (tmp_path / "fixed.txt").read_text() == "done"


def test_fix_cli_no_paths_runs_the_full_node(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	(tmp_path / "tasks.py").write_text(_TIDY.format(scope="."))
	monkeypatch.chdir(tmp_path)
	monkeypatch.setattr("sys.stdin", io.StringIO(""))
	assert fix_cli([]) == 0
	assert (tmp_path / "fixed.txt").read_text() == "done"


def test_fix_cli_reads_stdin_post_tool_batch_event(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	write_files(tmp_path, "x.py")
	(tmp_path / "tasks.py").write_text(_TIDY.format(scope="."))
	monkeypatch.chdir(tmp_path)
	event = json.dumps({"tool_calls": [{"tool_input": {"file_path": str(tmp_path / "x.py")}}]})
	monkeypatch.setattr("sys.stdin", io.StringIO(event))
	assert fix_cli([]) == 0
	assert (tmp_path / "fixed.txt").read_text() == "done"


def test_fix_cli_empty_post_tool_batch_event_is_noop(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	(tmp_path / "tasks.py").write_text(_TIDY.format(scope="."))
	monkeypatch.chdir(tmp_path)
	monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps({"tool_calls": [{"tool_input": {}}]})))
	assert fix_cli([]) == 0
	assert not (tmp_path / "fixed.txt").exists()


_STOP_EVENT = json.dumps({"hook_event_name": "Stop", "session_id": "s-1", "prompt_id": "p-1"})


@pytest.mark.parametrize("tasks", [_TIDY.format(scope="."), "x = 1\n"])
def test_fix_cli_marks_a_stop_events_prompt_settled_after_the_fix_whatever_it_found(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tasks: str
) -> None:
	"""The async Stop-hook nudge waits on this marker, so it is written whether the project
	registers a fix node or not."""
	(tmp_path / "tasks.py").write_text(tasks)
	monkeypatch.chdir(tmp_path)
	monkeypatch.setattr("camas.core.hook_event.tempfile.gettempdir", lambda: str(tmp_path))
	monkeypatch.setattr("sys.stdin", io.StringIO(_STOP_EVENT))
	assert fix_cli([]) == 0
	assert settled_marker("s-1").read_text(encoding="utf-8") == "p-1"
	assert (tmp_path / "fixed.txt").exists() == ("tidy" in tasks)


def test_fix_cli_dry_run_marks_no_prompt(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
	(tmp_path / "tasks.py").write_text(_TIDY.format(scope="."))
	monkeypatch.chdir(tmp_path)
	monkeypatch.setattr("camas.core.hook_event.tempfile.gettempdir", lambda: str(tmp_path))
	monkeypatch.setattr("sys.stdin", io.StringIO(_STOP_EVENT))
	assert fix_cli(["--dry-run"]) == 0
	assert not settled_marker("s-1").exists()
	assert not (tmp_path / "fixed.txt").exists()


def test_fix_cli_does_nothing_while_a_subagent_shares_the_checkout(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	(tmp_path / "tasks.py").write_text(_TIDY.format(scope="."))
	monkeypatch.setattr("camas.core.hook_event.tempfile.gettempdir", lambda: str(tmp_path))
	event = {
		**json.loads(_STOP_EVENT),
		"background_tasks": [{"id": "a1", "type": "subagent", "status": "running"}],
	}
	monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(event)))
	assert fix_cli(["--root", str(tmp_path)]) == 0
	assert not settled_marker("s-1").exists()
	assert not (tmp_path / "fixed.txt").exists()


def test_fix_cli_refuses_a_root_that_is_not_a_directory(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	(tmp_path / "tasks.py").write_text(_TIDY.format(scope="."))
	monkeypatch.setattr("sys.stdin", io.StringIO(""))
	root = tmp_path / "missing"
	assert fix_cli(["--root", str(root)]) == 2
	assert capsys.readouterr().err == f"camas mcp fix: --root {root}: not a directory\n"
	assert not (tmp_path / "fixed.txt").exists()


def test_fix_cli_noop_without_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
	monkeypatch.chdir(tmp_path)
	assert fix_cli(["--paths", "x.py"]) == 0


def test_fix_cli_noop_without_registered_fix(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	(tmp_path / "tasks.py").write_text(
		"from camas import Config, Task\n_ = Config(default_task=Task('echo hi'))\n"
	)
	monkeypatch.chdir(tmp_path)
	assert fix_cli(["--paths", "x.py"]) == 0


def test_fix_cli_noop_when_scope_covers_nothing(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	write_files(tmp_path, "docs/readme.md")
	(tmp_path / "tasks.py").write_text(_TIDY.format(scope="src"))
	monkeypatch.chdir(tmp_path)
	assert fix_cli(["--paths", "docs/readme.md"]) == 0
	assert not (tmp_path / "fixed.txt").exists()


def test_fix_cli_dry_run_shows_plan(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	write_files(tmp_path, "x.py")
	(tmp_path / "tasks.py").write_text(_TIDY.format(scope="."))
	monkeypatch.chdir(tmp_path)
	assert fix_cli(["--paths", "x.py", "--dry-run"]) == 0
	out = capsys.readouterr().out
	assert "Dry run" in out
	assert not (tmp_path / "fixed.txt").exists()


def test_fix_cli_dry_run_no_match(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	write_files(tmp_path, "docs/readme.md")
	(tmp_path / "tasks.py").write_text(_TIDY.format(scope="src"))
	monkeypatch.chdir(tmp_path)
	assert fix_cli(["--paths", "docs/readme.md", "--dry-run"]) == 0
	out = capsys.readouterr().out
	assert "No task leaf covers docs/readme.md — nothing to run." in out


def test_dispatch_paths_scopes_to_changed(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	write_files(tmp_path, "src/app.py")
	monkeypatch.chdir(tmp_path)
	task = Task("ruff check {paths}", name="lint", paths=".")
	with pytest.raises(SystemExit, match="0"):
		dispatch(_state({"lint": task}), ["--dry-run", "lint", "--paths", "src/app.py"])
	assert "ruff check src/app.py" in capsys.readouterr().out


def test_dispatch_paths_splits_commas(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	write_files(tmp_path, "a.py", "b.py", "c.py")
	monkeypatch.chdir(tmp_path)
	task = Task("ruff check {paths}", name="lint", paths=".")
	with pytest.raises(SystemExit):
		dispatch(
			_state({"lint": task}),
			["--dry-run", "lint", "--paths", "a.py, b.py", "--paths", "c.py"],
		)
	assert "ruff check a.py b.py c.py" in capsys.readouterr().out


def test_dispatch_paths_never_hands_a_path_over_as_an_option(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	write_files(tmp_path, "--fix", "a.py")
	monkeypatch.chdir(tmp_path)
	task = Task("ruff check {paths}", name="lint", paths=".")
	with pytest.raises(SystemExit, match="0"):
		dispatch(_state({"lint": task}), ["--dry-run", "lint", "--paths=--fix,a.py"])
	assert "ruff check ./--fix a.py\n" in capsys.readouterr().out


def test_dispatch_paths_no_match_skips(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	write_files(tmp_path, "src/app.py")
	monkeypatch.chdir(tmp_path)
	task = Task("cargo check {paths}", name="rust", paths="rust")
	with pytest.raises(SystemExit, match="0"):
		dispatch(_state({"rust": task}), ["rust", "--paths", "src/app.py"])
	out = capsys.readouterr().out
	assert "src/app.py" in out
	assert "nothing to run" in out


def test_dispatch_paths_empty_skips(capsys: pytest.CaptureFixture[str]) -> None:
	task = Task("ruff check {paths}", name="lint", paths=".")
	with pytest.raises(SystemExit, match="0"):
		dispatch(_state({"lint": task}), ["lint", "--paths", ""])
	assert "(no paths given)" in capsys.readouterr().out


def _as_agent(monkeypatch: pytest.MonkeyPatch) -> None:
	monkeypatch.setenv("CLAUDECODE", "1")
	monkeypatch.delenv("CAMAS_AGENT", raising=False)
	monkeypatch.delenv("CAMAS_NO_MCP_HINT", raising=False)


def test_mcp_cli_hint_names_the_mcp_tools_and_the_opt_out() -> None:
	hint = mcp_cli_hint()
	for tool in ("camas_run", "camas_gate", "camas_list", "camas_check", "camas_docs"):
		assert tool in hint
	assert "CAMAS_NO_MCP_HINT" in hint


def test_dispatch_prints_mcp_hint_to_stderr_under_agent(
	monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	_as_agent(monkeypatch)
	with pytest.raises(SystemExit, match="0"):
		dispatch(_state({"check": Task("echo hi", name="check")}), ["--dry-run", "check"])
	captured = capsys.readouterr()
	assert mcp_cli_hint() in captured.err
	assert mcp_cli_hint() not in captured.out


def test_dispatch_prints_mcp_hint_on_help(
	monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	_as_agent(monkeypatch)
	with pytest.raises(SystemExit, match="0"):
		dispatch(_state({"check": Task("echo hi", name="check")}), ["check", "--help"])
	assert mcp_cli_hint() in capsys.readouterr().err


def test_dispatch_prints_mcp_hint_on_list(
	monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	_as_agent(monkeypatch)
	with pytest.raises(SystemExit, match="0"):
		dispatch(_state({"check": Task("echo hi", name="check")}), ["--list"])
	assert mcp_cli_hint() in capsys.readouterr().err


def test_dispatch_prints_mcp_hint_for_github_matrix(
	monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	_as_agent(monkeypatch)
	task = Parallel(Task("echo {PY}"), matrix={"PY": ("3.12", "3.13")})
	with pytest.raises(SystemExit, match="0"):
		dispatch(_state({"check": task}), ["--github-matrix", "check"])
	captured = capsys.readouterr()
	assert mcp_cli_hint() in captured.err
	assert mcp_cli_hint() not in captured.out


def test_dispatch_skips_mcp_hint_when_silenced(
	monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	_as_agent(monkeypatch)
	monkeypatch.setenv("CAMAS_NO_MCP_HINT", "1")
	with pytest.raises(SystemExit, match="0"):
		dispatch(_state({"check": Task("echo hi", name="check")}), ["--dry-run", "check"])
	assert mcp_cli_hint() not in capsys.readouterr().err


def test_dispatch_no_mcp_hint_off_agent(
	monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	monkeypatch.delenv("CLAUDECODE", raising=False)
	monkeypatch.delenv("CAMAS_AGENT", raising=False)
	with pytest.raises(SystemExit, match="0"):
		dispatch(_state({"check": Task("echo hi", name="check")}), ["--dry-run", "check"])
	assert mcp_cli_hint() not in capsys.readouterr().err


def test_fix_cli_records_at_the_scope_it_ran(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	"""The ``PostToolBatch`` fix hook ran with ``effects=()``, so it observed nothing either —
	the fix node's leaves were invisible to every later ``--under`` decision.
	"""
	write_files(tmp_path, "x.py")
	(tmp_path / "tasks.py").write_text(_TIDY.format(scope="."))
	monkeypatch.chdir(tmp_path)
	timings.ensure_camas_dir(tmp_path / ".camas")
	assert fix_cli(["--paths", "x.py"]) == 0
	assert set(timings.load(tmp_path / ".camas")) == {timings.CacheKey("tidy", 1)}


def test_run_under_with_paths_reads_the_observation_it_recorded(
	tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
	"""#218/#224 on the CLI: budgeting the already-scoped tree looked up a nameless leaf's injected
	label while the run recorded the canonical one, so it stayed unmeasured however often it ran.
	Two runs through the effect that actually records: the second must budget from the first.
	"""
	from camas.effect.timings import Timings

	camas = tmp_path / ".camas"
	camas.mkdir()
	source = Parallel(Task(("python", "-c", "pass", "{paths}"), paths="."))
	observed = timings.observed(camas, source, ("a.py",))
	effects = (Timings(camas_dir=camas).for_run(observed.scope, observed.identities),)
	assert (
		run_under(
			source,
			60.0,
			changed=("a.py",),
			camas_dir=camas,
			effects=effects,
			jobs=None,
			dry_run=False,
			passthrough=(),
		)
		== 0
	)
	assert "1 unmeasured" in capsys.readouterr().out
	assert (
		run_under(
			source,
			60.0,
			changed=("a.py",),
			camas_dir=camas,
			effects=effects,
			jobs=None,
			dry_run=False,
			passthrough=(),
		)
		== 0
	)
	assert "0 unmeasured" in capsys.readouterr().out


def test_run_under_reports_when_no_leaf_covers_the_changed_paths(
	tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
	camas = tmp_path / ".camas"
	camas.mkdir()
	source = Parallel(Task("echo scoped {paths}", name="scoped", paths="src"))
	assert (
		run_under(
			source,
			60.0,
			changed=("docs/readme.md",),
			camas_dir=camas,
			effects=(),
			jobs=None,
			dry_run=False,
			passthrough=(),
		)
		== 0
	)
	assert "No task leaf covers docs/readme.md" in capsys.readouterr().out


def test_run_under_reports_when_the_budget_drops_the_last_runnable_leaf(
	tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
	from camas import Pipe

	camas = tmp_path / ".camas"
	camas.mkdir()
	timings.record(camas, [timings.Observation(timings.CacheKey("gen", 0), 9.0, True)])
	source = Pipe(
		Task("cargo clippy", name="gen"),
		Task("clippy-sarif {paths}", name="sarif", paths="docs"),
	)
	assert (
		run_under(
			source,
			1.0,
			changed=("src/x.rs",),
			camas_dir=camas,
			effects=(),
			jobs=None,
			dry_run=False,
			passthrough=(),
		)
		== 0
	)
	assert (
		"The budget dropped the last runnable leaf for the changed paths — nothing to run."
		in capsys.readouterr().out
	)


def test_paths_that_all_fall_outside_the_repo_run_nothing_even_under_a_budget(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	"""``--under`` exits before the scoping guard is reached, so a request naming only paths that
	normalize away would have run the whole tree — the opposite of what scoping was asked for.
	"""
	task = Task("echo scoped {paths}", name="scoped", paths=".")
	monkeypatch.setattr("sys.argv", ["camas"])
	monkeypatch.chdir(tmp_path)
	with pytest.raises(SystemExit, match="0"):
		dispatch(
			_state({"check": task}, Config()),
			["check", "--paths", __file__, "--under", "60"],
		)
	assert "nothing to run" in capsys.readouterr().out


def test_fix_cli_paths_all_outside_repo_fix_nothing(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	"""Paths that all normalize away are not the same as passing none — running the whole fix
	tree over an unrelated edit is what the scoping was asked to prevent."""
	(tmp_path / "tasks.py").write_text(_TIDY.format(scope="."))
	monkeypatch.chdir(tmp_path)
	assert fix_cli(["--paths", __file__]) == 0
	assert not (tmp_path / "fixed.txt").exists()


def test_fix_cli_dry_run_reports_unusable_paths(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	"""A dry run always reports what it found — even when every path normalized away."""
	(tmp_path / "tasks.py").write_text(_TIDY.format(scope="."))
	monkeypatch.chdir(tmp_path)
	assert fix_cli(["--dry-run", "--paths", __file__]) == 0
	assert f"No task leaf covers {__file__} — nothing to run." in capsys.readouterr().out


_AGENT_ONLY_LINT = Pipe(
	Task(
		(
			"python",
			"-c",
			"import pathlib, sys; pathlib.Path('argv').write_text(repr(sys.argv[1:]))",
		),
		agent_format=("--json", "raw"),
	),
	Task(("python", "-c", "import pathlib; pathlib.Path('converted').touch()")),
	agent_only=True,
	name="lint",
)


def test_an_agent_run_collapses_an_agent_only_pipe_to_its_first_stage(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	_as_agent(monkeypatch)
	monkeypatch.chdir(tmp_path)
	with pytest.raises(SystemExit, match="0"):
		dispatch(_state({"lint": _AGENT_ONLY_LINT}), ["lint", "--effects", "()"])
	assert (tmp_path / "argv").read_text() == "[]"
	assert not (tmp_path / "converted").exists()


def test_github_matrix_emits_an_agent_only_pipe_child_as_its_own_job(
	monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	monkeypatch.delenv("CLAUDECODE", raising=False)
	monkeypatch.delenv("CAMAS_AGENT", raising=False)
	other = Task(("python", "-c", "pass"), name="other")
	with pytest.raises(SystemExit, match="0"):
		dispatch(
			_state(
				{"lint": _AGENT_ONLY_LINT, "other": other, "ci": Parallel(_AGENT_ONLY_LINT, other)}
			),
			["--github-matrix=tasks", "ci"],
		)
	assert json.loads(capsys.readouterr().out) == {"task": ["lint", "other"]}


_AGENT_ONLY_FIX = (
	"from camas import Claude, Config, Pipe, Task\n"
	"touch = 'import pathlib, sys; pathlib.Path(sys.argv[1]).touch()'\n"
	"fix = Pipe(\n"
	"    Task(('python', '-c', touch, 'produced')),\n"
	"    Task(('python', '-c', touch, 'converted')),\n"
	"    agent_only=True,\n"
	")\n"
	"_ = Config(agent=Claude(fix=fix))\n"
)


def test_fix_cli_collapses_an_agent_only_pipe_to_its_first_stage(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	(tmp_path / "tasks.py").write_text(_AGENT_ONLY_FIX)
	monkeypatch.chdir(tmp_path)
	monkeypatch.setattr("sys.stdin", io.StringIO(""))
	assert fix_cli([]) == 0
	assert (tmp_path / "produced").exists()
	assert not (tmp_path / "converted").exists()


def test_paths_start_at_the_current_folder(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	write_files(tmp_path, "pkg/sub/a.py", "sub/b.py")
	monkeypatch.chdir(tmp_path / "pkg")
	state = _state({"lint": Task("ruff check {paths}")})._replace(source=tmp_path / "tasks.py")
	with pytest.raises(SystemExit, match="0"):
		dispatch(state, ["--dry-run", "lint", "--paths", "sub"])
	assert "ruff check pkg/sub\n" in capsys.readouterr().out


def test_a_missing_path_is_an_error(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	write_files(tmp_path, "a.py")
	(tmp_path / "tasks.py").write_text(_TIDY.format(scope="."))
	monkeypatch.chdir(tmp_path)
	with pytest.raises(SystemExit, match="2"):
		dispatch(_state({"lint": Task("ruff check {paths}")}), ["lint", "--paths", "a.py,typo"])
	assert f"error: --paths: no such file or folder in {tmp_path}: typo;" in capsys.readouterr().err
	assert fix_cli(["--paths", "typo"]) == 2
	assert "camas mcp fix: --paths: no such file or folder" in capsys.readouterr().err
	assert not (tmp_path / "fixed.txt").exists()


@pytest.mark.parametrize(
	("listed", "fixed"),
	[(["gone.py", "x.py"], "['x.py']"), (["gone.py"], None), (["src", "."], None)],
)
def test_fix_cli_gets_only_the_files_of_an_event_that_exist(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch, listed: list[str], fixed: str | None
) -> None:
	write_files(tmp_path, "x.py", "src/a.py")
	(tmp_path / "tasks.py").write_text(
		"from camas import Claude, Config, Task\n"
		"tidy = Task(('python', '-c', 'import pathlib, sys; "
		"pathlib.Path(\"fixed.txt\").write_text(repr(sys.argv[1:]))', '{paths}'), mutates=True)\n"
		"_ = Config(agent=Claude(fix=tidy))\n"
	)
	monkeypatch.chdir(tmp_path)
	event = {"tool_calls": [{"tool_input": {"file_path": path}} for path in listed]}
	monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(event)))
	assert fix_cli([]) == 0
	written = tmp_path / "fixed.txt"
	assert (written.read_text() if written.exists() else None) == fixed
