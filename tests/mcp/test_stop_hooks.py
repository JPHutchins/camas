# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

"""The two Stop hooks ``camas mcp init --claude`` writes, run the way Claude Code runs a Stop
event's hooks — in parallel, on the same event — as real processes; and which checkout each
invocation of ``camas mcp`` acts on."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from contextlib import ExitStack
from typing import TYPE_CHECKING

import pytest
from mcp.client.session import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.types import TextContent

from camas.core.hook_event import HookEvent, record_settled, record_settling, settled_marker

from ..repositories import add_worktree, git

if TYPE_CHECKING:
	from collections.abc import Awaitable, Callable, Mapping
	from pathlib import Path

_TASKS = (
	"from camas import Claude, Config, Task\n"
	"fix = Task(('python', '-c', \"import pathlib, time; time.sleep(3); "
	"pathlib.Path('sample.txt').write_text('clean')\"), name='fix', mutates=True)\n"
	"check = Task(('python', '-c', \"import pathlib, sys; "
	"sys.exit('dirty' in pathlib.Path('sample.txt').read_text())\"), name='check')\n"
	"_ = Config(default_task=check, agent=Claude(fix=fix))\n"
)


_ROOT_VARIABLES: tuple[str, ...] = ("CAMAS_PROJECT_DIR", "CLAUDE_PROJECT_DIR")


def _env(temp: Path, **extra: str) -> dict[str, str]:
	return {
		**{key: value for key, value in os.environ.items() if key not in _ROOT_VARIABLES},
		"TMPDIR": str(temp),
		"TEMP": str(temp),
		"TMP": str(temp),
		**extra,
	}


def test_the_parallel_stop_hooks_check_only_after_the_fix_settles(tmp_path: Path) -> None:
	"""A slow fix cleans a file the check rejects; the nudge, started alongside it, must wait
	for the fix to settle and find the workspace green — not wake the agent over a residual the
	fix was still settling."""
	(tmp_path / "tasks.py").write_text(_TASKS)
	(tmp_path / "sample.txt").write_text("dirty")
	temp = tmp_path / "tmp"
	temp.mkdir()
	env = _env(temp)
	event = json.dumps(
		{
			"hook_event_name": "Stop",
			"session_id": "s-1",
			"prompt_id": "p-1",
			"stop_hook_active": False,
		}
	)
	hooks = (("fix",), ("gate", "--under", "5s", "--nudge"))
	logs = tuple(tmp_path / f"{args[0]}.log" for args in hooks)
	with ExitStack() as stack:
		outputs = tuple(stack.enter_context(log.open("w")) for log in logs)
		procs = tuple(
			subprocess.Popen(
				[sys.executable, "-m", "camas", "mcp", *args],
				cwd=tmp_path,
				stdin=subprocess.PIPE,
				stdout=output,
				stderr=subprocess.STDOUT,
				text=True,
				env=env,
			)
			for args, output in zip(hooks, outputs, strict=True)
		)
		for proc in procs:
			assert proc.stdin is not None
			proc.stdin.write(event)
			proc.stdin.close()
		fix, nudge = (proc.wait(timeout=120) for proc in procs)
	assert fix == 0, logs[0].read_text()
	assert nudge == 0, logs[1].read_text()
	assert (tmp_path / "sample.txt").read_text() == "clean"


_WITNESS_TASKS = (
	"from camas import Claude, Config, Task\n"
	"fix = Task(('python', '-c', \"import pathlib; pathlib.Path('fixed.txt').touch()\"),"
	" name='fix', mutates=True)\n"
	"check = Task(('python', '-c', \"import pathlib, sys; pathlib.Path('checked.txt').touch(); "
	"sys.exit(pathlib.Path('dirty.txt').exists())\"), name='check')\n"
	"_ = Config(default_task=check, agent=Claude(fix=fix))\n"
)
_NUDGE = ("gate", "--nudge", "--nudge-exit", "3")


@pytest.fixture
def temp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
	"""The temporary directory of every process here, this one included."""
	directory = tmp_path / "temp"
	directory.mkdir()
	monkeypatch.setattr("tempfile.tempdir", str(directory))
	return directory


@pytest.fixture
def main_project(repository: Path) -> Path:
	(repository / "project" / "tasks.py").write_text(_WITNESS_TASKS)
	git(repository, "commit", "-am", "tasks")
	return repository / "project"


@pytest.fixture
def worktree_project(main_project: Path, tmp_path: Path) -> Path:
	return add_worktree(main_project.parent, tmp_path / "agent-a1") / "project"


def _run(
	cwd: Path,
	temp: Path,
	*args: str,
	event: Mapping[str, object],
	env: Mapping[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
	return subprocess.run(
		[sys.executable, "-m", "camas", "mcp", *args],
		cwd=cwd,
		input=json.dumps(event),
		capture_output=True,
		text=True,
		encoding="utf-8",
		env=_env(temp, **(env or {})),
		timeout=120,
		check=False,
	)


def _stop(cwd: Path | None, *running: str) -> dict[str, object]:
	return {
		"hook_event_name": "Stop",
		"session_id": "s-1",
		"prompt_id": "p-1",
		"stop_hook_active": False,
		**({} if cwd is None else {"cwd": str(cwd)}),
		"background_tasks": [
			{"id": agent_id, "type": "subagent", "status": "running"} for agent_id in running
		],
	}


def _written(project: Path) -> set[str]:
	return {path.name for path in project.glob("*ed.txt")}


def test_the_stop_hooks_act_on_the_worktree_the_event_came_from(
	main_project: Path, worktree_project: Path, temp: Path
) -> None:
	(worktree_project / "dirty.txt").touch()
	env = {"CLAUDE_PROJECT_DIR": str(main_project)}
	event = _stop(worktree_project)
	assert _run(main_project, temp, "fix", event=event, env=env).returncode == 0
	assert _written(worktree_project) == {"fixed.txt"}
	assert _run(main_project, temp, "gate", event=event, env=env).returncode == 2
	assert _written(worktree_project) == {"fixed.txt", "checked.txt"}
	assert _written(main_project) == set()


@pytest.mark.parametrize("outside", [True, False])
def test_an_event_from_no_checkout_of_the_repository_leaves_the_project_as_it_was(
	main_project: Path, tmp_path: Path, temp: Path, outside: bool
) -> None:
	event = _stop(tmp_path if outside else None)
	assert _run(main_project, temp, "fix", event=event).returncode == 0
	assert _run(main_project, temp, "gate", event=event).returncode == 0
	assert _written(main_project) == {"fixed.txt", "checked.txt"}


def test_the_stop_hooks_do_nothing_while_a_subagent_shares_the_checkout(
	main_project: Path, worktree_project: Path, temp: Path
) -> None:
	(main_project / "dirty.txt").touch()
	shared = _stop(main_project, "a1", "a2")
	assert _run(main_project, temp, "fix", event=shared).returncode == 0
	assert not settled_marker("s-1").exists()
	assert _run(main_project, temp, *_NUDGE, event=shared).returncode == 0
	assert _written(main_project) == set()

	isolated = _stop(main_project, "a1")
	assert _run(main_project, temp, "fix", event=isolated).returncode == 0
	nudged = _run(main_project, temp, *_NUDGE, event=isolated)
	assert nudged.returncode == 3, nudged.stderr
	assert _written(main_project) == {"fixed.txt", "checked.txt"}
	assert _written(worktree_project) == set()


@pytest.mark.parametrize(
	("dirty", "flags", "code"),
	[(True, ("--nudge-exit", "3"), 3), (False, ("--nudge-exit", "3"), 0), (True, (), 2)],
)
def test_the_nudge_wakes_the_agent_with_the_exit_code_it_was_given(
	tmp_path: Path, temp: Path, dirty: bool, flags: tuple[str, ...], code: int
) -> None:
	(tmp_path / "tasks.py").write_text(_WITNESS_TASKS)
	if dirty:
		(tmp_path / "dirty.txt").touch()
	assert _run(tmp_path, temp, "gate", "--nudge", *flags, event={}).returncode == code


async def test_a_second_nudge_gates_after_the_first(
	tmp_path: Path, temp: Path, wait_until: Callable[[Callable[[], bool], float], Awaitable[None]]
) -> None:
	"""The first may have read the tree before the newest edits, so its verdict can't stand in for
	the second's."""
	(tmp_path / "tasks.py").write_text(
		"import pathlib\n"
		"with pathlib.Path('loads.txt').open('a') as loads: print('loaded', file=loads)\n"
		f"{_WITNESS_TASKS}"
	)
	loads = tmp_path / "loads.txt"
	(tmp_path / "dirty.txt").touch()
	awaited = HookEvent(None, "s-1", "p-1", False)
	record_settling(awaited)

	def nudge(event: Mapping[str, object]) -> subprocess.Popen[str]:
		process = subprocess.Popen(
			[sys.executable, "-m", "camas", "mcp", *_NUDGE],
			cwd=tmp_path,
			stdin=subprocess.PIPE,
			stderr=subprocess.DEVNULL,
			text=True,
			encoding="utf-8",
			env=_env(temp),
		)
		assert process.stdin is not None
		process.stdin.write(json.dumps(event))
		process.stdin.close()
		return process

	with nudge(_stop(tmp_path)) as first:
		try:
			await wait_until(loads.exists, 60.0)
			with nudge({}) as second:
				try:
					with pytest.raises(subprocess.TimeoutExpired):
						second.wait(timeout=2)
					assert loads.read_text() == "loaded\n"
					record_settled(awaited)
					assert first.wait(timeout=60) == 3
					assert second.wait(timeout=60) == 3
				finally:
					second.kill()
		finally:
			first.kill()
	assert loads.read_text() == "loaded\n" * 2


def test_the_root_flag_beats_the_environment_and_the_event_still_picks_the_worktree(
	main_project: Path, worktree_project: Path, tmp_path: Path, temp: Path
) -> None:
	other = tmp_path / "other"
	other.mkdir()
	(other / "tasks.py").write_text(_WITNESS_TASKS)
	env = dict.fromkeys(_ROOT_VARIABLES, str(other))
	(main_project / "dirty.txt").touch()
	root = ("--root", str(main_project))
	assert _run(other, temp, "fix", *root, event={}, env=env).returncode == 0
	assert _run(other, temp, "gate", *root, event={}, env=env).returncode == 2
	assert _written(main_project) == {"fixed.txt", "checked.txt"}
	assert _written(worktree_project) == set()
	event = _stop(worktree_project)
	assert _run(other, temp, "fix", *root, event=event, env=env).returncode == 0
	assert _run(other, temp, "gate", *root, event=event, env=env).returncode == 0
	assert _written(worktree_project) == {"fixed.txt", "checked.txt"}
	assert _written(other) == set()


async def test_the_server_serves_the_project_its_root_flag_names(
	tmp_path: Path, temp: Path
) -> None:
	for name in ("ours", "other"):
		(tmp_path / name).mkdir()
		(tmp_path / name / "tasks.py").write_text(
			f"from camas import Task\n{name}_task = Task('echo hi')\n"
		)
	other = tmp_path / "other"
	server = StdioServerParameters(
		command=sys.executable,
		args=["-m", "camas", "mcp", "--root", str(tmp_path / "ours")],
		cwd=other,
		env=_env(temp, **dict.fromkeys(_ROOT_VARIABLES, str(other))),
	)
	async with stdio_client(server) as (read, write), ClientSession(read, write) as client:
		await client.initialize()
		(listing,) = (await client.call_tool("camas_list", {})).content
	assert isinstance(listing, TextContent)
	assert "ours_task" in listing.text
	assert "other_task" not in listing.text


def test_the_server_refuses_a_root_that_is_not_a_directory(tmp_path: Path, temp: Path) -> None:
	root = tmp_path / "missing"
	refused = _run(tmp_path, temp, "--root", str(root), event={})
	assert (refused.returncode, refused.stdout) == (2, "")
	assert refused.stderr == f"camas mcp: --root {root}: not a directory\n"


def _camas(cwd: Path, temp: Path, *args: str) -> subprocess.CompletedProcess[str]:
	return subprocess.run(
		[sys.executable, "-m", "camas", *args],
		cwd=cwd,
		stdin=subprocess.DEVNULL,
		capture_output=True,
		text=True,
		encoding="utf-8",
		env=_env(temp),
		timeout=120,
		check=False,
	)


def test_a_nested_worktree_without_tasks_never_uses_the_checkout_around_it(
	repository: Path, temp: Path
) -> None:
	git(repository, "rm", "project/tasks.py")
	git(repository, "commit", "-m", "no tasks")
	linked = add_worktree(repository, repository / ".claude" / "worktrees" / "agent-x")
	(repository / "tasks.py").write_text(_WITNESS_TASKS)
	(repository / "dirty.txt").touch()
	event = _stop(linked)
	assert _run(repository, temp, "fix", event=event).returncode == 0
	assert _run(repository, temp, *_NUDGE, event=event).returncode == 0
	named = _camas(linked, temp, "fix")
	assert named.returncode == 2
	assert "no task named 'fix'" in named.stderr
	assert list(repository.rglob("*ed.txt")) == []


def test_a_project_below_the_top_of_a_worktree_finds_the_tasks_at_its_top(
	repository: Path, temp: Path
) -> None:
	linked = add_worktree(repository, repository / ".claude" / "worktrees" / "agent-x")
	(linked / "project" / "tasks.py").unlink()
	(linked / "tasks.py").write_text(_WITNESS_TASKS)
	event = _stop(linked / "project")
	assert _run(repository / "project", temp, "fix", event=event).returncode == 0
	assert _run(repository / "project", temp, "gate", event=event).returncode == 0
	assert _camas(linked / "project", temp, "check").returncode == 0
	assert _written(linked) == {"fixed.txt", "checked.txt"}
	assert _written(repository) == set()


def test_a_submodule_finds_the_tasks_of_the_repository_around_it(
	repository: Path, tmp_path: Path, temp: Path
) -> None:
	library = tmp_path / "library"
	library.mkdir()
	(library / "library.txt").touch()
	git(library, "init", "-b", "main")
	git(library, "add", ".")
	git(library, "commit", "-m", "init")
	git(
		repository,
		"-c",
		"protocol.file.allow=always",
		"submodule",
		"add",
		str(library),
		"vendored",
	)
	(repository / "tasks.py").write_text(_WITNESS_TASKS)
	submodule = repository / "vendored"
	assert _camas(submodule, temp, "check").returncode == 0
	assert _run(submodule, temp, "fix", event={}).returncode == 0
	assert _written(repository) == {"fixed.txt", "checked.txt"}
