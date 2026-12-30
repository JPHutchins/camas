# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

"""`camas_run` runs what a bare `camas` runs in CI, with the tasks that nested projects run there."""

from __future__ import annotations

import os
import re
import subprocess
import sys
from typing import TYPE_CHECKING

import pytest
from mcp.types import CallToolResult, TextContent

from camas.mcp import serve
from camas.mcp.serve import Compat, Session
from camas.mcp.wire import RunResponse

from ..repositories import write_files

if TYPE_CHECKING:
	from pathlib import Path

CHILD = """from camas import Claude, Config, Task
dev = Task("echo ran-dev")
full = Task("echo ran-full")
agentic = Task("echo ran-agentic")
_ = Config(default_task=dev, github_task=full, agent=Claude(fix=dev, check=agentic))
"""
BETWEEN = """from camas import Claude, Config, Parallel, Project, Task
lint = Task("echo ran-lint")
deep = Project("deep")
ci = Parallel(lint, deep)
_ = Config(default_task=lint, github_task=ci, agent=Claude(fix=lint, check=lint))
"""
ROOT = """from camas import Claude, Config, Parallel, Project, Task
a = Task("echo a")
sub = Project("sub")
"""
HELD = "ci = Parallel(a, sub)\n_ = Config(default_task=a, github_task=ci)\n"
HELD_BY_NO_VARIABLE = "_ = Config(default_task=a, github_task=Parallel(a, sub))\n"
AGENT_TASKS = (
	"ci = Parallel(a, sub)\n"
	"_ = Config(default_task=a, github_task=ci, agent=Claude(fix=a, check=a, default=a))\n"
)


@pytest.fixture(autouse=True)
def an_agent(monkeypatch: pytest.MonkeyPatch) -> None:
	monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
	monkeypatch.setenv("CLAUDECODE", "1")


def _session(base: Path, config: str) -> Session:
	write_files(base, "sub/deep/x")
	(base / "tasks.py").write_text(ROOT + config, encoding="utf-8")
	(base / "sub/deep/tasks.py").write_text(CHILD, encoding="utf-8")
	if not (base / "sub/tasks.py").exists():
		(base / "sub/tasks.py").write_text(CHILD, encoding="utf-8")
	return Session(serve.resolve_project(base), base, Compat(emit_structured=True))


async def _ran(session: Session, **arguments: object) -> list[str]:
	result = await serve.run_call(session, arguments)
	assert result.isError is False
	resp = RunResponse.model_validate(result.structuredContent)
	commands = (
		[leaf.command for leaf in resp.leaves]
		if resp.tree is None
		else re.findall(r": (echo .+?)(?:  |$)", resp.tree, re.MULTILINE)
	)
	return [command.split()[-1] for command in commands]


def _text(result: CallToolResult) -> str:
	return "\n".join(block.text for block in result.content if isinstance(block, TextContent))


async def _refused(session: Session, **arguments: object) -> str:
	result = await serve.run_call(session, arguments)
	assert result.isError is True
	return _text(result)


@pytest.mark.parametrize("config", [HELD, HELD_BY_NO_VARIABLE, AGENT_TASKS])
@pytest.mark.parametrize("how", [{}, {"dry_run": True}, {"under": 60.0}])
async def test_a_nested_project_runs_its_ci_task(
	tmp_path: Path, config: str, how: dict[str, object]
) -> None:
	assert await _ran(_session(tmp_path, config), as_github=True, **how) == ["a", "ran-full"]


@pytest.mark.parametrize("how", [{}, {"dry_run": True}, {"under": 60.0}])
async def test_a_project_of_a_nested_project_runs_its_ci_task(
	tmp_path: Path, how: dict[str, object]
) -> None:
	(tmp_path / "sub").mkdir()
	(tmp_path / "sub/tasks.py").write_text(BETWEEN, encoding="utf-8")
	session = _session(tmp_path, HELD)
	assert await _ran(session, as_github=True, **how) == ["a", "ran-lint", "ran-full"]


@pytest.mark.parametrize(("config", "label"), [(HELD, "ci"), (HELD_BY_NO_VARIABLE, "CI task")])
async def test_the_answer_has_the_names_of_the_tasks(
	tmp_path: Path, config: str, label: str
) -> None:
	result = await serve.run_call(_session(tmp_path, config), {"as_github": True})
	leaves = RunResponse.model_validate(result.structuredContent).leaves
	assert [leaf.name for leaf in leaves] == ["a", "sub.full"]
	assert f"camas_run {label!r}: PASSED" in _text(result)


async def test_the_name_of_the_ci_task_still_runs_the_agent_check(tmp_path: Path) -> None:
	assert await _ran(_session(tmp_path, HELD), task="ci") == ["a", "ran-agentic"]


async def test_without_a_github_task_ci_runs_the_default_task(tmp_path: Path) -> None:
	session = _session(
		tmp_path, "_ = Config(default_task=Parallel(a, sub), agent=Claude(fix=a, check=a))"
	)
	assert await _ran(session, as_github=True) == ["a", "ran-dev"]


@pytest.mark.parametrize("config", ["", "_ = Config(agent=Claude(fix=a, check=a))"])
@pytest.mark.parametrize("how", [{}, {"under": 60.0}])
async def test_a_project_without_a_ci_task_is_an_error(
	tmp_path: Path, config: str, how: dict[str, object]
) -> None:
	said = await _refused(_session(tmp_path, config), as_github=True, **how)
	assert "'as_github' has no task to run" in said


@pytest.mark.parametrize("how", [{}, {"under": 60.0}])
async def test_a_task_beside_as_github_is_refused(tmp_path: Path, how: dict[str, object]) -> None:
	said = await _refused(_session(tmp_path, HELD), task="ci", as_github=True, **how)
	assert "'as_github' cannot be combined with 'task'" in said


async def test_a_tool_does_not_see_ci(tmp_path: Path) -> None:
	looks = "import os; raise SystemExit('GITHUB_ACTIONS' in os.environ)"
	session = _session(
		tmp_path, f"_ = Config(github_task=Task(({sys.executable!r}, '-c', {looks!r})))\n"
	)
	result = await serve.run_call(session, {"as_github": True})
	assert RunResponse.model_validate(result.structuredContent).returncode == 0


async def test_as_github_takes_matrix_overrides(tmp_path: Path) -> None:
	session = _session(
		tmp_path,
		"_ = Config(default_task=a, github_task=Parallel('echo {PY}', sub, "
		"matrix={'PY': ('3.13', '3.14')}))\n",
	)
	assert await _ran(session, as_github=True, matrix_overrides={"PY": ["3.14"]}) == [
		"3.14",
		"ran-full",
	]


def _bare_camas_in_ci(base: Path) -> None:
	subprocess.run(
		[sys.executable, "-m", "camas"],
		cwd=base,
		env={**os.environ, "GITHUB_ACTIONS": "true"},
		stdin=subprocess.DEVNULL,
		capture_output=True,
		check=True,
	)


async def test_as_github_leaves_out_the_effects_of_ci(tmp_path: Path) -> None:
	posted = tmp_path / "posted"
	session = _session(
		tmp_path,
		"from pathlib import Path\nfrom camas import Effect\n"
		"class Posts(Effect[None]):\n"
		f"\tasync def setup(self, task): Path({str(posted)!r}).touch()\n"
		"\tasync def on_event(self, event, states, ctx): pass\n"
		"\tasync def teardown(self, ctxs): pass\n"
		"_ = Config(github_task=a, default_github_effects=(Posts(),))\n",
	)
	assert await _ran(session, as_github=True) == ["a"]
	assert not posted.exists()
	_bare_camas_in_ci(tmp_path)
	assert posted.exists()


async def test_as_github_takes_paths_and_args(tmp_path: Path) -> None:
	scoped = _session(
		tmp_path, "lint = Task('echo {paths}')\n_ = Config(github_task=Parallel(lint, sub))\n"
	)
	assert await _ran(scoped, as_github=True, paths=["sub/deep/x"]) == ["sub/deep/x", "ran-full"]
	leaf = _session(tmp_path, "_ = Config(default_task=sub, github_task=a)\n")
	assert await _ran(leaf, as_github=True, args=["-v"]) == ["-v"]
