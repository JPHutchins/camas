# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

"""A task that a variable holds has its name in every tree of `Config`."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from camas import Claude, Config
from camas.main.check import scoping_warnings
from camas.main.compose import load_scope
from camas.v0.task import Group

if TYPE_CHECKING:
	from collections.abc import Callable
	from pathlib import Path

	from camas.main.state import LoadOk
	from camas.v0.task import TaskNode

HEAD = """from camas import Claude, Config, Parallel, Project, Sequential, Task
py = Task("black {paths}", mutates=True)
sort = Task("isort {paths}", mutates=True)
both = Parallel(py, sort)
"""


def _agent(config: Config) -> Claude:
	assert isinstance(config.agent, Claude)
	return config.agent


FIELDS: tuple[tuple[str, Callable[[Config], TaskNode | None]], ...] = (
	("default_task=X", lambda config: config.default_task),
	("github_task=X", lambda config: config.github_task),
	("agent=Claude(fix=X)", lambda config: _agent(config).fix),
	("agent=Claude(fix=py, check=X)", lambda config: _agent(config).check),
	("agent=Claude(fix=py, default=X)", lambda config: _agent(config).default),
)


def _load(folder: Path, text: str) -> LoadOk:
	folder.mkdir(exist_ok=True)
	(folder / "tasks.py").write_text(HEAD + text, encoding="utf-8")
	return load_scope(folder / "tasks.py")


def _shape(node: TaskNode | None) -> object:
	return (
		(node.name, *map(_shape, node.tasks))
		if isinstance(node, Group)
		else None
		if node is None
		else node.name
	)


@pytest.mark.parametrize(("field", "tree"), FIELDS)
@pytest.mark.parametrize(
	("written", "shape"),
	[
		("Parallel(py, sort)", (None, "py", "sort")),
		("Sequential(Parallel(py, 'x'), sort)", (None, (None, "py", None), "sort")),
		("Sequential(both, 'x')", (None, ("both", "py", "sort"), None)),
		("Parallel(py, name='label')", ("label", "py")),
	],
)
def test_the_tasks_in_a_group_written_in_config_have_their_names(
	tmp_path: Path,
	field: str,
	tree: Callable[[Config], TaskNode | None],
	written: str,
	shape: object,
) -> None:
	config = _load(tmp_path, f"_ = Config({field.replace('X', written)})").config
	assert config is not None
	assert _shape(tree(config)) == shape


@pytest.mark.parametrize(("field", "tree"), FIELDS)
@pytest.mark.parametrize("name", ["py", "both"])
def test_a_field_that_is_a_bound_task_is_that_task(
	tmp_path: Path, field: str, tree: Callable[[Config], TaskNode | None], name: str
) -> None:
	loaded = _load(tmp_path, f"_ = Config({field.replace('X', name)})")
	assert loaded.config is not None
	assert tree(loaded.config) == loaded.tasks[name]


@pytest.mark.parametrize(("field", "tree"), FIELDS)
def test_names_stay_beside_a_nested_project(
	tmp_path: Path, field: str, tree: Callable[[Config], TaskNode | None]
) -> None:
	inner = "Config(default_task=Parallel(py, sort), agent=Claude(fix=Parallel(py, sort)))"
	_load(tmp_path / "sub", f"_ = {inner}")
	config = _load(
		tmp_path,
		"sub = Project('sub')\nci = Parallel(py, sub)\n"
		f"_ = Config({field.replace('X', 'Sequential(ci, sort)')})",
	).config
	assert config is not None
	assert _shape(tree(config)) == (None, ("ci", "py", (None, "sub.py", "sub.sort")), "sort")


def test_a_label_stays_beside_a_nested_project(tmp_path: Path) -> None:
	_load(tmp_path / "sub", "_ = Config(default_task=py)")
	config = _load(
		tmp_path,
		"sub = Project('sub')\nci = Parallel(py, sub, name='label')\n_ = Config(github_task=ci)",
	).config
	assert config is not None
	assert _shape(config.github_task) == ("label", "py", "sub.py")


def test_check_reports_a_task_once(tmp_path: Path) -> None:
	loaded = _load(
		tmp_path, "_ = Config(default_task=both, agent=Claude(fix=Parallel(py, sort)))\n"
	)
	said = scoping_warnings(loaded.tasks, loaded.config, loaded.source)
	assert len([line for line in said if line.startswith("task 'py' rewrites files")]) == 1
	assert not [line for line in said if "black" in line]
