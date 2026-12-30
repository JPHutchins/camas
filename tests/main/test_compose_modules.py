# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import sys
from types import ModuleType
from typing import TYPE_CHECKING

import pytest

from camas import Parallel, Project
from camas.main.compose import load_py_tasks_state, state_from_scope
from camas.main.compose.modules import project_modules
from camas.main.state import LoadOk
from camas.paths import camas_package_dir

if TYPE_CHECKING:
	from collections.abc import Iterator
	from pathlib import Path

	from camas.main.state import TasksState

pytestmark = pytest.mark.fast

AXIS_TASKS = (
	"from camas import Config, Parallel, Task\n"
	"{imports}\n"
	"sweep = Parallel(Task('run {{AXIS}}'), matrix={{'AXIS': AXIS}})\n"
	"_ = Config(default_task=sweep)\n"
)


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
	monkeypatch.setattr(sys, "path", [str(tmp_path), *sys.path])
	before = dict(sys.modules)
	yield tmp_path
	for name in sys.modules.keys() - before.keys():
		del sys.modules[name]


def _write(path: Path, content: str) -> None:
	path.parent.mkdir(parents=True, exist_ok=True)
	path.write_text(content, encoding="utf-8")


def _axis(state: TasksState, task: str = "sweep") -> tuple[str, ...]:
	assert isinstance(state, LoadOk), state
	node = state.tasks[task]
	assert isinstance(node, Parallel)
	assert node.matrix is not None
	return tuple(node.matrix["AXIS"])


@pytest.mark.parametrize(
	("helper", "imports"),
	[
		("axis_helper.py", "from axis_helper import AXIS"),
		("axis_package/values.py", "from axis_package.values import AXIS"),
		("axis_package/values.py", "from axis_package import values; AXIS = values.AXIS"),
	],
	ids=["module", "namespace_submodule", "namespace_attribute"],
)
def test_an_edited_helper_changes_the_next_load(project: Path, helper: str, imports: str) -> None:
	_write(project / "tasks.py", AXIS_TASKS.format(imports=imports))
	_write(project / helper, "AXIS = ('a',)\n")
	assert _axis(load_py_tasks_state(project / "tasks.py")) == ("a",)
	_write(project / helper, "AXIS = ('a', 'b')\n")
	assert _axis(load_py_tasks_state(project / "tasks.py")) == ("a", "b")


def test_a_module_added_after_the_first_load_is_importable(project: Path) -> None:
	_write(project / "tasks.py", AXIS_TASKS.format(imports="AXIS = ('inline',)"))
	assert _axis(load_py_tasks_state(project / "tasks.py")) == ("inline",)
	_write(project / "added_helper.py", "AXIS = ('added',)\n")
	_write(project / "tasks.py", AXIS_TASKS.format(imports="from added_helper import AXIS"))
	assert _axis(load_py_tasks_state(project / "tasks.py")) == ("added",)


def test_children_share_one_fresh_helper_per_load(project: Path) -> None:
	evaluations = project / "evaluations"
	count = f"with open({str(evaluations)!r}, 'a') as f: f.write('x')\n"
	_write(
		project / "tasks.py",
		"from camas import Project\napps = Project('apps')\nlibs = Project('libs')\n",
	)
	for child in ("apps", "libs"):
		_write(
			project / child / "tasks.py",
			AXIS_TASKS.format(imports="from shared_helper import AXIS"),
		)
	_write(project / "shared_helper.py", f"{count}AXIS = ('a',)\n")
	first = load_py_tasks_state(project / "tasks.py")
	assert (_axis(first, "apps.sweep"), _axis(first, "libs.sweep")) == (("a",), ("a",))
	assert evaluations.read_text() == "x"
	_write(project / "shared_helper.py", f"{count}AXIS = ('a', 'b')\n")
	second = load_py_tasks_state(project / "tasks.py")
	assert (_axis(second, "apps.sweep"), _axis(second, "libs.sweep")) == (("a", "b"), ("a", "b"))
	assert evaluations.read_text() == "xx"


def test_a_running_tasks_file_keeps_its_modules(project: Path) -> None:
	_write(
		project / "libs" / "tasks.py", AXIS_TASKS.format(imports="from running_helper import AXIS")
	)
	_write(project / "running_helper.py", "AXIS = ('a',)\n")
	load_py_tasks_state(project / "libs" / "tasks.py")
	helper = sys.modules["running_helper"]
	state = state_from_scope({"__file__": str(project / "tasks.py"), "libs": Project("libs")})
	assert _axis(state, "libs.sweep") == ("a",)
	assert sys.modules["running_helper"] is helper


@pytest.mark.parametrize("installed", ["site-packages", "environment"])
def test_an_installed_module_inside_the_project_is_kept(
	project: Path, monkeypatch: pytest.MonkeyPatch, installed: str
) -> None:
	monkeypatch.setattr(sys, "prefix", str(project / "environment"))
	monkeypatch.setattr(sys, "path", [str(project / installed), *sys.path])
	_write(project / installed / "installed_helper.py", "AXIS = ('a',)\n")
	_write(project / "tasks.py", AXIS_TASKS.format(imports="from installed_helper import AXIS"))
	load_py_tasks_state(project / "tasks.py")
	helper = sys.modules["installed_helper"]
	load_py_tasks_state(project / "tasks.py")
	assert sys.modules["installed_helper"] is helper


def test_an_environment_around_the_project_does_not_keep_its_modules(
	project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	monkeypatch.setattr(sys, "base_prefix", str(project.parent))
	_write(project / "tasks.py", AXIS_TASKS.format(imports="from enclosed_helper import AXIS"))
	_write(project / "enclosed_helper.py", "AXIS = ('a',)\n")
	load_py_tasks_state(project / "tasks.py")
	assert project_modules(project) == ("enclosed_helper",)


def test_camas_is_never_a_project_module() -> None:
	assert "camas.main.compose" in sys.modules
	assert not [
		name
		for name in project_modules(camas_package_dir().parent)
		if name.partition(".")[0] == "camas"
	]


def test_modules_without_a_usable_file_are_kept(
	project: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
	monkeypatch.chdir(project)
	unset, relative = ModuleType("unset_file"), ModuleType("relative_file")
	unset.__file__ = None
	relative.__file__ = "relative_file.py"
	monkeypatch.setitem(sys.modules, "unset_file", unset)
	monkeypatch.setitem(sys.modules, "relative_file", relative)
	assert project_modules(project) == ()
