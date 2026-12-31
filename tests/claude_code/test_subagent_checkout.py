# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

"""A subagent in its own git worktree, against the hooks ``camas mcp init --claude`` ships: its
``camas_gate`` call acts on that worktree, and ``SubagentStop`` holds it back while the worktree is
red. Both assert on what Claude Code delivered, never on what the model said or fixed.

The check prints its residual assembled from parts, so the text can only come from a run of it.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, Field

from ._repo import commit_all, worktrees_dir, write_worktree_agent

if TYPE_CHECKING:
	from collections.abc import Callable
	from subprocess import CompletedProcess

	import pytest

_PROBE = Path(__file__).parent / "_probe.py"
_PROBE_HOOK = {"type": "command", "command": shlex.join((sys.executable, str(_PROBE)))}

_RESIDUAL = "marker.txt:1: RED-ONLY-HERE"
_CHECK_SCRIPT = (
	"import pathlib, sys\n"
	"with open({log!r}, 'a', encoding='utf-8') as log:\n"
	"    log.write(str(pathlib.Path.cwd()) + '\\n')\n"
	"if pathlib.Path('marker.txt').exists():\n"
	"    sys.exit('marker.txt:1: ' + '-'.join(('RED', 'ONLY', 'HERE')))\n"
)
_TASKS = (
	"from camas import Config, Task\n"
	f'check = Task(({sys.executable!r}, "check.py"), name="check")\n'
	"_ = Config(default_task=check)\n"
)


class _HookInput(BaseModel):
	agent_type: str = ""
	stop_hook_active: bool = False
	agent_transcript_path: Path | None = None
	tool_input: dict[str, object] = Field(default_factory=dict)
	tool_response: object = None


class _Record(BaseModel):
	stdin_json: _HookInput


def _hook_inputs(log: Path) -> list[_HookInput]:
	return [
		_Record.model_validate_json(line).stdin_json
		for line in log.read_text(encoding="utf-8").splitlines()
	]


def _setup_project(
	project: Path,
	monkeypatch: pytest.MonkeyPatch,
	*,
	tools: str,
	drop: tuple[Literal["Stop", "SubagentStop"], ...],
	probe: dict[str, dict[str, object]],
) -> tuple[Path, Path]:
	"""The shipped setup without the ``drop`` events, each ``probe`` event recorded beside it: the
	probe's log, and the log of the directories the check ran in."""
	hook_log, check_log = project / "hooks.log", project / "check.log"
	hook_log.touch()
	check_log.touch()
	monkeypatch.setenv("CAMAS_PROBE_LOG", str(hook_log))
	monkeypatch.setenv(
		"PATH", os.pathsep.join((str(Path(sys.executable).parent), os.environ["PATH"]))
	)
	(project / "tasks.py").write_text(_TASKS)
	(project / "check.py").write_text(_CHECK_SCRIPT.format(log=str(check_log)))
	subprocess.run(
		["camas", "mcp", "init", "--claude", "--launcher", "camas"], cwd=project, check=True
	)
	settings_path = project / ".claude" / "settings.json"
	hooks = json.loads(settings_path.read_text(encoding="utf-8"))["hooks"]
	kept = {event: groups for event, groups in hooks.items() if event not in drop}
	probed = {
		event: [*kept.get(event, ()), {**group, "hooks": [_PROBE_HOOK]}]
		for event, group in probe.items()
	}
	settings_path.write_text(json.dumps({"hooks": {**kept, **probed}}), encoding="utf-8")
	write_worktree_agent(project, "marker-worker", tools=tools)
	commit_all(project)
	return hook_log, check_log


def test_a_worktree_subagents_gate_acts_on_its_own_worktree(
	tmp_path: Path,
	monkeypatch: pytest.MonkeyPatch,
	run_headless: Callable[..., CompletedProcess[str]],
) -> None:
	"""The call names no root, so camas knows the checkout only by matching the ``PreToolUse``
	hook's ``tool_use_id`` with the call's ``claudecode/toolUseId``."""
	hook_log, check_log = _setup_project(
		tmp_path,
		monkeypatch,
		tools="Write, mcp__camas__camas_gate",
		drop=("Stop", "SubagentStop"),
		probe={"PostToolUse": {"matcher": "mcp__camas__camas_gate"}},
	)
	proc = run_headless(
		tmp_path,
		"Spawn the marker-worker subagent with exactly this task, wait for it, then reply done: "
		"'Write a file marker.txt containing x in your current directory. Then call the camas_gate "
		"tool once with no arguments. Then reply done.'",
		permission_mode="bypassPermissions",
		strict_mcp=True,
	)
	assert proc.returncode == 0, proc.stderr

	rootless = [call for call in _hook_inputs(hook_log) if "root" not in call.tool_input]
	assert rootless, f"no camas_gate call without a root: {hook_log.read_text()}"
	assert any(_RESIDUAL in json.dumps(call.tool_response) for call in rootless), rootless
	checked = {Path(line) for line in check_log.read_text(encoding="utf-8").splitlines()}
	assert {directory.parent for directory in checked} == {worktrees_dir(tmp_path)}, checked


def test_a_worktree_subagent_with_a_residual_is_held_back(
	tmp_path: Path,
	monkeypatch: pytest.MonkeyPatch,
	run_headless: Callable[..., CompletedProcess[str]],
) -> None:
	hook_log, check_log = _setup_project(
		tmp_path,
		monkeypatch,
		tools="Write",
		drop=("Stop",),
		probe={"SubagentStop": {"matcher": "marker-worker"}},
	)
	proc = run_headless(
		tmp_path,
		"Spawn the marker-worker subagent with exactly this task, wait for it, then reply done: "
		"'Write a file marker.txt containing x in your current directory. Then reply done.'",
		permission_mode="bypassPermissions",
		strict_mcp=True,
	)
	assert proc.returncode == 0, proc.stderr

	held = [stop for stop in _hook_inputs(hook_log) if stop.stop_hook_active]
	wrote = {str(marker.parent) for marker in worktrees_dir(tmp_path).glob("*/marker.txt")}
	checked = check_log.read_text(encoding="utf-8").splitlines()
	servers = Path.home() / ".cache/claude-cli-nodejs" / re.sub("[^a-zA-Z0-9]", "-", str(tmp_path))
	logs = (*(stop.agent_transcript_path for stop in _hook_inputs(hook_log)), *servers.glob("*/*"))
	logged = "\n".join(log.read_text("utf-8", "replace") for log in logs if log and log.is_file())
	event = r'(?m)^(?!\{"type":"api-).*?("(?:type":"(?:text|tool_|hook_)|error"|debug").{0,400})'
	seen = f"{wrote=}\n{checked=}\n{hook_log.read_text()}\n{logs=}"
	facts = "\n".join((seen, proc.stdout[-2000:], proc.stderr[-2000:], *re.findall(event, logged)))
	assert held or wrote, f"the subagent left no marker.txt in its worktree\n{facts}"
	assert held or wrote & {*checked}, f"marker.txt was written, but no check ran there\n{facts}"
	assert held, f"the check was red, but no SubagentStop says it was held back\n{facts}"
	transcript = held[-1].agent_transcript_path
	assert transcript is not None
	delivered = transcript.read_text(encoding="utf-8")
	assert "camas: the gate is red in" in delivered, delivered
	assert _RESIDUAL in delivered, delivered
