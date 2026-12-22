# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import os
import subprocess
import sys
from typing import TYPE_CHECKING, Final

import pytest

from camas import Command, Parallel, Param, Task
from camas.main.dispatch import dispatch
from camas.main.state import LoadErr, LoadOk

from ..repositories import write_files

if TYPE_CHECKING:
	from pathlib import Path

_FMT: Final = Task("ruff format {paths}", paths=".")


def _hook(argv: list[str], source: Path | None = None) -> int | str | None:
	state = LoadOk(
		tasks={
			"fmt": _FMT,
			"web": Task("eslint {paths}", paths="web"),
			"matrixed": Parallel(_FMT, matrix={"PY": ("3.13", "3.14")}),
		},
		source=source,
		scope_effects={},
		commands={"release": Command("release {version}", params={"version": Param(str)})},
	)
	with pytest.raises(SystemExit) as exited:
		dispatch(state, ["hook", *argv])
	return exited.value.code


@pytest.mark.parametrize(
	("argv", "planned"),
	[
		pytest.param(["fmt", "--dry-run", "a.py", "b.py"], "format a.py b.py\n", id="appended"),
		pytest.param(["fmt", "a.py", "--dry-run", "b.py"], "format a.py b.py\n", id="flag-between"),
		pytest.param(["--dry-run", "fmt", "a.py"], "format a.py\n", id="flag-first"),
		pytest.param(["fmt", "--dry-run"], "format .\n", id="whole-without-paths"),
		pytest.param(["fmt", "--dry-run", "a,b.py"], "format a,b.py\n", id="comma"),
		pytest.param(["fmt", "--dry-run", "a b.py"], "format 'a b.py'\n", id="space"),
		pytest.param(
			["fmt", "--dry-run", "--", "-b.py", "a.py"], "format ./-b.py a.py\n", id="separator"
		),
		pytest.param(
			["fmt", "--dry-run", "--paths", "a.py,b.py", "c.py"],
			"format a.py b.py c.py\n",
			id="with-paths-option",
		),
		pytest.param(
			["matrixed", "--dry-run", "--PY", "3.13", "a.py"],
			"format a.py  PY=3.13\n",
			id="matrix-axis",
		),
	],
)
def test_every_positional_after_the_task_is_a_path(
	capsys: pytest.CaptureFixture[str],
	monkeypatch: pytest.MonkeyPatch,
	tmp_path: Path,
	argv: list[str],
	planned: str,
) -> None:
	write_files(tmp_path, "a.py", "b.py", "c.py", "-b.py", "a,b.py", "a b.py")
	monkeypatch.chdir(tmp_path)
	assert _hook(argv) == 0
	assert planned in capsys.readouterr().out


def test_paths_are_relative_to_the_current_directory(
	capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
	write_files(tmp_path, "sub/a.py", "outside.py")
	monkeypatch.chdir(tmp_path)
	argv = ["fmt", "--dry-run", "sub/a.py", "outside.py"]
	assert _hook(argv, source=tmp_path / "sub" / "tasks.py") == 0
	assert "format a.py\n" in capsys.readouterr().out


@pytest.mark.parametrize("path", ["docs/a.md", __file__, ""])
def test_paths_no_leaf_covers_run_nothing(
	capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path, path: str
) -> None:
	write_files(tmp_path, "docs/a.md")
	monkeypatch.chdir(tmp_path)
	assert _hook(["web", path]) == 0
	assert f"No task leaf covers {path}" in capsys.readouterr().out


@pytest.mark.parametrize(
	("argv", "error"),
	[
		pytest.param([], "hook needs a task", id="no-task"),
		pytest.param(["--", "a.py"], "hook needs a task", id="paths-only"),
		pytest.param(["--list"], "hook needs a task", id="informational-flag"),
		pytest.param(["release", "a.py"], "'release' is a Command", id="command-with-paths"),
		pytest.param(["release"], "'release' is a Command", id="command"),
		pytest.param(["fmt", "-a.py"], "unrecognized arguments: -a.py", id="dashed-path"),
		pytest.param(["lint", "a.py"], "no task named 'lint'", id="unknown-task"),
	],
)
def test_usage_errors_exit_2(
	capsys: pytest.CaptureFixture[str], argv: list[str], error: str
) -> None:
	assert _hook(argv) == 2
	assert error in capsys.readouterr().err


def test_a_tasks_file_that_does_not_load_fails_the_hook(
	capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
	broken = LoadErr(tmp_path / "tasks.py", RuntimeError("boom"))
	with pytest.raises(SystemExit) as exited:
		dispatch(broken, ["hook", "fmt", "a.py"])
	assert exited.value.code not in {0, None}
	assert "boom" in capsys.readouterr().err


def test_help_is_the_tasks_own(capsys: pytest.CaptureFixture[str]) -> None:
	assert _hook(["fmt", "--help"]) == 0
	assert "usage: camas fmt [-h]" in capsys.readouterr().out


def test_an_agent_gets_no_mcp_hint(
	capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
	monkeypatch.setenv("CLAUDECODE", "1")
	monkeypatch.delenv("CAMAS_NO_MCP_HINT", raising=False)
	assert _hook(["fmt", "--dry-run", __file__]) == 0
	assert capsys.readouterr().err == ""


def test_pre_commit_gets_lines_and_no_agent_only_pipe(tmp_path: Path) -> None:
	write_files(tmp_path, "a.py", "b.py")
	(tmp_path / "tasks.py").write_text(
		"from camas import Parallel, Pipe, Task\n"
		"seen = Task(('python', '-c', 'import pathlib, sys; pathlib.Path(\"seen\").write_text(repr(sys.argv[1:]))', '{paths}'))\n"
		"piped = Pipe(\n"
		"  Task(('python', '-c', 'print(1)')),\n"
		"  Task(('python', '-c', 'import pathlib; pathlib.Path(\"converted\").touch()')),\n"
		"  agent_only=True,\n"
		")\n"
		"precommit = Parallel(seen, piped)\n",
		encoding="utf-8",
	)
	result = subprocess.run(
		[sys.executable, "-m", "camas", "hook", "precommit", "a.py", "b.py"],
		cwd=tmp_path,
		env={
			**{k: v for k, v in os.environ.items() if k not in {"CLAUDECODE", "CAMAS_AGENT"}},
			"GITHUB_ACTIONS": "",
			"NO_COLOR": "1",
			"PRE_COMMIT": "1",
		},
		capture_output=True,
		text=True,
		encoding="utf-8",
		check=False,
	)
	assert result.returncode == 0, result.stderr
	assert (tmp_path / "seen").read_text() == "['a.py', 'b.py']"
	assert "[seen] success" in result.stdout
	assert "\x1b[K" not in result.stdout, "Termtree redraws"
	assert not (tmp_path / "converted").exists()


@pytest.mark.parametrize("path", ["typo", "../typo"])
def test_a_missing_path_is_an_error(
	capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path, path: str
) -> None:
	monkeypatch.chdir(tmp_path)
	assert _hook(["web", path]) == 2
	assert f"error: camas hook: no such file or folder in {tmp_path}: {path};" in (
		capsys.readouterr().err
	)
