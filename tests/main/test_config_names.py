# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import os
import subprocess
import sys
from typing import TYPE_CHECKING

import pytest
from mcp.types import TextContent

from camas.main.compose import load_scope
from camas.mcp import serve
from camas.mcp.serve import Compat, Session
from camas.mcp.wire import ListResponse

if TYPE_CHECKING:
	from pathlib import Path

CHILD = """from camas import Claude, Config, Task
dev = Task("echo ran-dev")
full = Task("echo ran-full")
agentic = Task("echo ran-agentic")
_ = Config(default_task=dev, github_task=full, agent=Claude(fix=dev, check=agentic))
"""
ROOT = """from camas import Claude, Config, Parallel, Project, Task
a = Task("echo a")
sub = Project("sub")
"""
NESTED = "ci = a | sub\nall = Parallel(a, sub)\n_ = Config(default_task=all, github_task=ci)\n"


@pytest.fixture(autouse=True)
def a_terminal(monkeypatch: pytest.MonkeyPatch) -> None:
	for name in ("GITHUB_ACTIONS", "CLAUDECODE", "CAMAS_AGENT"):
		monkeypatch.delenv(name, raising=False)


def _project(base: Path, root: str, child: str = CHILD) -> Path:
	(base / "sub").mkdir()
	(base / "sub/tasks.py").write_text(child, encoding="utf-8")
	(base / "tasks.py").write_text(ROOT + root, encoding="utf-8")
	return base


def _camas(base: Path, *args: str, github: bool) -> subprocess.CompletedProcess[str]:
	return subprocess.run(
		[sys.executable, "-m", "camas", *args],
		cwd=base,
		env={
			**{k: v for k, v in os.environ.items() if not k.startswith("GITHUB_")},
			**({"GITHUB_ACTIONS": "true"} if github else {}),
			"CLAUDECODE": "1",
			"NO_COLOR": "1",
		},
		stdin=subprocess.DEVNULL,
		capture_output=True,
		text=True,
		encoding="utf-8",
		check=False,
	)


def _list_text(base: Path) -> str:
	result = serve.list_call(Session(serve.resolve_project(base), base, Compat()), {})
	assert result.isError is False
	return "\n".join(block.text for block in result.content if isinstance(block, TextContent))


def _listed(base: Path) -> ListResponse:
	session = Session(serve.resolve_project(base), base, Compat(emit_structured=True))
	return ListResponse.model_validate(serve.list_call(session, {}).structuredContent)


@pytest.mark.parametrize(
	("config", "names"),
	[
		pytest.param(NESTED, ("all", "ci", "ci"), id="contains-a-project"),
		pytest.param(
			"_ = Config(default_task=sub, github_task=sub)",
			("sub.dev", "sub.full", "sub.full"),
			id="is-a-project",
		),
		pytest.param(
			"_ = Config(default_task=sub, agent=Claude(fix=a, check=sub))",
			("sub.dev", None, "sub.agentic"),
			id="check-is-a-project",
		),
		pytest.param(
			"_ = Config(github_task=a, agent=Claude(fix=a, default=sub))",
			(None, "a", "sub.agentic"),
			id="agent-default-is-a-project",
		),
		pytest.param(
			"_ = Config(default_task=Project('sub'))",
			(None, None, None),
			id="project-of-no-variable",
		),
		pytest.param(
			"_ = Config(github_task=Parallel(a, name='ci'))", (None, None, None), id="only-name="
		),
		pytest.param(
			"ci = Task('echo b')\n_ = Config(github_task=Parallel(a, name='ci'))",
			(None, None, None),
			id="name-of-another-task",
		),
		pytest.param(
			"ci = Parallel(a, name='pipeline')\n_ = Config(github_task=ci)",
			(None, "ci", "ci"),
			id="variable-beside-name=",
		),
		pytest.param("_ = Config(github_task=Task('b'))", (None, None, None), id="unnamed"),
		pytest.param(
			"_ci = a | sub\n_ = Config(github_task=_ci)", (None, None, None), id="private"
		),
	],
)
def test_a_default_is_a_name_that_runs_it_or_null(
	tmp_path: Path, config: str, names: tuple[str | None, ...]
) -> None:
	base = _project(tmp_path, config)
	listed = _listed(base)
	assert (listed.default, listed.github_default, listed.run_default) == names
	assert load_scope(base / "tasks.py").tasks.keys() >= {name for name in names if name}
	assert [t.name for t in listed.tasks if t.is_default] == [n for n in names[:1] if n]
	assert [t.name for t in listed.tasks if t.is_github_default] == [n for n in names[1:2] if n]


def test_a_project_of_a_project_keeps_the_name_of_its_task(tmp_path: Path) -> None:
	base = _project(
		tmp_path,
		"_ = Config(github_task=sub)",
		"from camas import Config, Project\ndeep = Project('deep')\n_ = Config(default_task=deep)\n",
	)
	(base / "sub/deep").mkdir()
	(base / "sub/deep/tasks.py").write_text(CHILD, encoding="utf-8")
	assert _listed(base).github_default == "sub.deep.dev"
	assert "exactly what CI runs" in _list_text(base)


def test_a_project_whose_task_has_no_name_is_named_by_its_variable(tmp_path: Path) -> None:
	base = _project(
		tmp_path,
		"_ = Config(github_task=sub)",
		"from camas import Config, Task\n_ = Config(default_task=Task('echo x'))\n",
	)
	assert _listed(base).github_default == "sub"
	assert "exactly what CI runs" not in _list_text(base)


def test_a_project_that_is_no_task_here_gives_no_name(tmp_path: Path) -> None:
	base = _project(
		tmp_path,
		"_ = Config(agent=Claude(fix=a, check=sub))",
		"from camas import Claude, Command, Config, Task\nflash = Command('echo x')\n"
		"_ = Config(agent=Claude(fix=Task('echo f'), check=Task('echo c')))\n",
	)
	assert _listed(base).run_default is None
	assert "sub" not in load_scope(base / "tasks.py").tasks


@pytest.mark.parametrize(
	("config", "named"),
	[
		("ci = Parallel(a, name='pipeline')\n_ = Config(default_task=ci)", "ci"),
		("_ = Config(default_task=Task('date +%Y-%m', name='stamp'))", "stamp"),
		("_ = Config(default_task=sub)", "echo ran-x"),
	],
)
def test_the_help_names_what_runs_without_an_argument(
	tmp_path: Path, config: str, named: str
) -> None:
	child = "from camas import Config, Task\n_ = Config(default_task=Task('echo ran-x'))\n"
	shown = _camas(_project(tmp_path, config, child), "--help", github=False).stdout
	assert f"with no argument, runs {named} " in " ".join(shown.split())


@pytest.mark.parametrize(
	("config", "name"),
	[
		(NESTED, "ci"),
		("_ = Config(github_task=Parallel(a, sub, name='ci'))", "a task without a name"),
	],
)
def test_a_nested_project_is_not_called_what_ci_runs(
	tmp_path: Path, config: str, name: str
) -> None:
	base = _project(tmp_path, config)
	(warning,) = _listed(base).warnings
	assert f"In CI, a bare `camas` runs {name}, which contains a nested project." in warning
	assert warning.endswith("To run the same tasks as there, call camas_run(as_github=true)")
	assert warning in _list_text(base).splitlines()
	assert "exactly what CI runs" not in _list_text(base)


def test_only_the_ci_task_with_a_nested_project_has_a_warning(tmp_path: Path) -> None:
	base = _project(tmp_path, "ci = a | sub\n_ = Config(default_task=ci, github_task=a)\n")
	assert _listed(base).warnings == ()
	assert "exactly what CI runs" in _list_text(base)


@pytest.mark.parametrize(
	("config", "name"),
	[
		("ci = a | sub\n_ = Config(default_task=ci)", "ci"),
		("_ = Config(default_task=a | sub)", "a task without a name"),
	],
)
def test_without_a_github_task_the_default_task_is_what_ci_runs(
	tmp_path: Path, config: str, name: str
) -> None:
	listed = _listed(_project(tmp_path, config))
	assert listed.github_default is None
	(warning,) = listed.warnings
	assert f"In CI, a bare `camas` runs {name}, which contains a nested project." in warning


@pytest.mark.parametrize("field", ["default_task", "github_task"])
def test_a_ci_task_without_a_nested_project_has_no_warning(tmp_path: Path, field: str) -> None:
	assert _listed(_project(tmp_path, f"ci = a | 'b'\n_ = Config({field}=ci)")).warnings == ()


@pytest.mark.parametrize(("github", "marked"), [(False, "all"), (True, "ci")])
@pytest.mark.parametrize("flag", ["--list", "--help"])
def test_the_command_line_marks_the_default_with_a_nested_project(
	tmp_path: Path, github: bool, marked: str, flag: str
) -> None:
	listed = _camas(_project(tmp_path, NESTED), flag, github=github).stdout
	assert f"  {marked} (default)" in listed
