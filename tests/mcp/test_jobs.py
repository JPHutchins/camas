# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

"""``CAMAS_JOBS`` limits every run that an agent or a hook starts without ``jobs``."""

from __future__ import annotations

import io
import json
from typing import TYPE_CHECKING, Any, Final

import pytest

from camas.main.dispatch import fix_cli
from camas.mcp import serve

from .checkouts import serving, text, write_transcript

if TYPE_CHECKING:
	from pathlib import Path

LEAF: Final = """\
import pathlib, sys, time
kind, own, other, window = sys.argv[1:5]
running, partner = pathlib.Path(f"{kind}-{own}"), pathlib.Path(f"{kind}-{other}")
overlapped = pathlib.Path(f"{kind}.overlapped")
running.touch()
deadline = time.monotonic() + float(window)
while not (partner.exists() or overlapped.exists()) and time.monotonic() < deadline:
	time.sleep(0.01)
if partner.exists():
	overlapped.touch()
running.unlink()
pathlib.Path(f"{kind}.ran").touch()
"""
TASKS: Final = """\
from camas import Claude, Config, Parallel, Task
def pair(kind, *paths):
	return Parallel(
		Task(("python", "leaf.py", kind, "a", "b", "{window}", *paths), name=f"{{kind}}-a"),
		Task(("python", "leaf.py", kind, "b", "a", "{window}", *paths), name=f"{{kind}}-b"),
	)
check = pair("check")
_ = Config(default_task=check, agent=Claude(fix=pair("fix", "{{paths}}")))
"""
BAD: Final = "CAMAS_JOBS expects a positive integer, got 'nope'"

TOOL_CALLS: Final = (
	pytest.param("camas_run", {"task": "check"}, {"check"}, id="run"),
	pytest.param("camas_run", {"task": "check", "under": 60}, {"check"}, id="run-under"),
	pytest.param("camas_gate", {"paths": ["a.txt"]}, {"fix", "check"}, id="gate"),
	pytest.param(
		"camas_gate", {"paths": ["a.txt"], "under": 60}, {"fix", "check"}, id="gate-under"
	),
	pytest.param("camas_fix", {"paths": ["a.txt"]}, {"fix"}, id="fix"),
)
GATE_ARGS: Final = (
	pytest.param((), 2, id="gate"),
	pytest.param(("--under", "60s", "--nudge"), 0, id="nudge"),
)


def _create_project(directory: Path, *, window: float) -> Path:
	"""Each leaf waits up to ``window`` seconds for its partner to run at the same time."""
	(directory / "leaf.py").write_text(LEAF)
	(directory / "a.txt").touch()
	(directory / "tasks.py").write_text(TASKS.format(window=window))
	return directory


def _marked(project: Path, mark: str) -> set[str]:
	return {file.stem for file in project.glob(f"*.{mark}")}


@pytest.mark.parametrize(("name", "arguments", "kinds"), TOOL_CALLS)
async def test_a_tool_takes_its_limit_from_the_environment(
	name: str,
	arguments: dict[str, Any],
	kinds: set[str],
	tmp_path: Path,
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	monkeypatch.setenv("CAMAS_JOBS", "1")
	project = _create_project(tmp_path, window=0.5)
	async with serving(project) as agent:
		assert not (await agent.call(name, arguments)).isError
	assert (_marked(project, "ran"), _marked(project, "overlapped")) == (kinds, set())


@pytest.mark.parametrize(("name", "arguments", "kinds"), TOOL_CALLS)
async def test_jobs_in_the_call_wins(
	name: str,
	arguments: dict[str, Any],
	kinds: set[str],
	tmp_path: Path,
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	monkeypatch.setenv("CAMAS_JOBS", "1")
	project = _create_project(tmp_path, window=30)
	async with serving(project) as agent:
		assert not (await agent.call(name, {**arguments, "jobs": 2})).isError
	assert _marked(project, "overlapped") == kinds


@pytest.mark.parametrize(("name", "arguments", "kinds"), TOOL_CALLS)
async def test_a_bad_limit_is_an_error_answer_and_the_server_lives(
	name: str,
	arguments: dict[str, Any],
	kinds: set[str],
	tmp_path: Path,
	monkeypatch: pytest.MonkeyPatch,
) -> None:
	monkeypatch.setenv("CAMAS_JOBS", "nope")
	project = _create_project(tmp_path, window=0)
	async with serving(project) as agent:
		refused = await agent.call(name, arguments)
		assert (refused.isError, text(refused)) == (True, BAD)
		assert _marked(project, "ran") == set()
		monkeypatch.setenv("CAMAS_JOBS", "1")
		assert not (await agent.call(name, arguments)).isError
	assert _marked(project, "ran") == kinds


async def test_the_gate_of_a_stopping_subagent_takes_its_limit_from_the_environment(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	monkeypatch.setenv("CAMAS_JOBS", "1")
	project = _create_project(tmp_path, window=0.5)
	edits = write_transcript(project / "t.jsonl", project / "a.txt")
	async with serving(project) as agent:
		assert await agent.stop(project, transcript=edits) == {}
	assert (_marked(project, "ran"), _marked(project, "overlapped")) == ({"fix", "check"}, set())


async def test_a_bad_limit_does_not_block_a_stopping_subagent(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	monkeypatch.setenv("CAMAS_JOBS", "nope")
	project = _create_project(tmp_path, window=0)
	edits = write_transcript(project / "t.jsonl", project / "a.txt")
	async with serving(project) as agent:
		assert await agent.stop(project, transcript=edits) == {}
	assert f"camas mcp: could not gate {project}: {BAD}" in capsys.readouterr().err
	assert _marked(project, "ran") == set()


@pytest.mark.parametrize(("args", "bad_exit"), GATE_ARGS)
def test_the_gate_command_takes_its_limit_from_the_environment(
	args: tuple[str, ...],
	bad_exit: int,
	tmp_path: Path,
	monkeypatch: pytest.MonkeyPatch,
	capsys: pytest.CaptureFixture[str],
) -> None:
	project = _create_project(tmp_path, window=0.5)
	argv = ["--root", str(project), "--paths", "a.txt", *args]
	monkeypatch.setenv("CAMAS_JOBS", "nope")
	assert serve.gate_cli(argv) == bad_exit
	assert f"camas mcp gate: {BAD}" in capsys.readouterr().err
	assert _marked(project, "ran") == set()
	monkeypatch.setenv("CAMAS_JOBS", "1")
	assert serve.gate_cli(argv) == 0
	assert (_marked(project, "ran"), _marked(project, "overlapped")) == ({"check"}, set())


async def test_a_red_gate_tool_names_the_limit_from_the_environment(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	monkeypatch.setenv("CAMAS_JOBS", "1")
	(_create_project(tmp_path, window=0) / "leaf.py").write_text("raise SystemExit(1)")
	async with serving(tmp_path) as agent:
		result = await agent.call("camas_gate", {"paths": ["a.txt"]})
	assert result.structuredContent is not None
	assert result.structuredContent["rerun"]["jobs"] == 1
	assert "--paths=a.txt --jobs 1 " in text(result)


def test_a_red_gate_command_names_the_limit_from_the_environment(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	monkeypatch.setenv("CAMAS_JOBS", "1")
	(_create_project(tmp_path, window=0) / "leaf.py").write_text("raise SystemExit(1)")
	assert serve.gate_cli(["--root", str(tmp_path), "--paths", "a.txt"]) == 2
	printed = capsys.readouterr()
	assert json.loads(printed.out)["rerun"]["jobs"] == 1
	assert "--paths=a.txt --jobs 1 " in printed.err


@pytest.mark.parametrize("paths", [(), ("--paths", "a.txt")])
def test_the_fix_command_takes_its_limit_from_the_environment(
	paths: tuple[str, ...],
	tmp_path: Path,
	monkeypatch: pytest.MonkeyPatch,
	capsys: pytest.CaptureFixture[str],
) -> None:
	project = _create_project(tmp_path, window=0.5)
	argv = ["--root", str(project), *paths]
	monkeypatch.setattr("sys.stdin", io.StringIO(""))
	monkeypatch.setenv("CAMAS_JOBS", "nope")
	assert fix_cli(argv) == 2
	assert f"camas mcp fix: {BAD}" in capsys.readouterr().err
	assert _marked(project, "ran") == set()
	monkeypatch.setenv("CAMAS_JOBS", "1")
	assert fix_cli(argv) == 0
	assert (_marked(project, "ran"), _marked(project, "overlapped")) == ({"fix"}, set())


@pytest.mark.parametrize("args", [("--dry-run",), ("--paths", "../out.txt")])
def test_the_fix_command_reports_a_bad_limit_with_nothing_to_run(
	args: tuple[str, ...],
	tmp_path: Path,
	monkeypatch: pytest.MonkeyPatch,
	capsys: pytest.CaptureFixture[str],
) -> None:
	(tmp_path / "out.txt").touch()
	(tmp_path / "project").mkdir()
	argv = ["--root", str(_create_project(tmp_path / "project", window=0)), *args]
	monkeypatch.setattr("sys.stdin", io.StringIO(""))
	assert fix_cli(argv) == 0
	monkeypatch.setenv("CAMAS_JOBS", "nope")
	assert fix_cli(argv) == 2
	assert f"camas mcp fix: {BAD}" in capsys.readouterr().err


def test_a_bad_limit_does_not_block_a_fix_hook(
	tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
	project = _create_project(tmp_path, window=0)
	monkeypatch.setenv("CAMAS_JOBS", "nope")
	monkeypatch.setattr(
		"sys.stdin", io.StringIO(json.dumps({"hook_event_name": "Stop", "session_id": "s-1"}))
	)
	assert fix_cli(["--root", str(project)]) == 0
	assert f"camas mcp fix: {BAD}" in capsys.readouterr().err
	assert _marked(project, "ran") == set()
