# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

"""Names for the tasks of `Config`, read before each `Project` is replaced by its tasks."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from ...v0.config import Config
from ...v0.task import Group, ProjectRef
from ..state import UNCONFIGURED, ConfigNames, NamedTask

if TYPE_CHECKING:
	from collections.abc import Callable, Collection, Mapping

	from ...v0.task import TaskNode


def config_names(
	scope: Mapping[str, object],
	tasks: Collection[str],
	names_in: Callable[[ProjectRef], ConfigNames],
) -> ConfigNames:
	"""
	>>> from camas import Parallel, Project, Task
	>>> sub = Project("sub")
	>>> child = ConfigNames(default=NamedTask("dev", nested=False))
	>>> def names(**scope: object) -> ConfigNames:
	...     return config_names(scope, {"sub", "sub.dev", "ci"}, lambda _: child)
	>>> names(sub=sub, _=Config(default_task=sub, github_task=sub)).github
	NamedTask(name='sub.dev', nested=False)
	>>> ci = Parallel(sub, name="other")
	>>> names(sub=sub, ci=ci, _=Config(github_task=ci)).run_default
	NamedTask(name='ci', nested=True)
	>>> names(_=Config(default_task=Task("a", name="a"))).default
	NamedTask(name=None, nested=False)
	"""
	config: Final = next((value for value in scope.values() if isinstance(value, Config)), None)
	if config is None:
		return UNCONFIGURED
	variables: Final = {
		id(value): name
		for name, value in scope.items()
		if name in tasks or (isinstance(value, ProjectRef) and not name.startswith("_"))
	}

	def named(
		node: TaskNode | ProjectRef | None, field: Callable[[ConfigNames], NamedTask | None]
	) -> NamedTask | None:
		if node is None:
			return None
		variable: Final = variables.get(id(node))
		child: Final = (
			field(names_in(node)) if isinstance(node, ProjectRef) and variable is not None else None
		)
		return (
			child._replace(name=f"{variable}.{child.name}")
			if child is not None and child.name is not None
			else NamedTask(variable if variable in tasks else None, nested=contains_project(node))
		)

	default: Final = named(config.default_task, lambda child: child.default)
	github: Final = named(config.github_task, lambda child: child.github or child.default)
	check: Final = (
		None if config.agent is None else named(config.agent.check, lambda child: child.check)
	)
	agent_default: Final = (
		None
		if config.agent is None
		else named(config.agent.default, lambda child: child.run_default)
	)
	return ConfigNames(
		default=default,
		github=github,
		check=check or default,
		run_default=agent_default or check or github or default,
	)


def contains_project(node: TaskNode | ProjectRef) -> bool:
	"""
	>>> from camas import Project, Task
	>>> contains_project(Task("a") + (Task("b") | Project("sub"))), contains_project(Task("a") | "b")
	(True, False)
	"""
	return isinstance(node, ProjectRef) or (
		isinstance(node, Group) and any(map(contains_project, node.tasks))
	)
