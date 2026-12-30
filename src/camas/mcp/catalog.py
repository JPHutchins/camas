# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Final

from ..core.attached import command_shape
from ..core.gate import strip_agent_only_pipes
from ..core.matrix import declared_variants, expand_matrix, overridable_axes
from ..core.timings import estimate
from ..main.expression import reference, to_expression
from ..main.state import UNCONFIGURED
from ..v0.command import Required, surfaced_params
from . import wire

if TYPE_CHECKING:
	from collections.abc import Mapping

	from ..core.timings import CacheKey, Estimate, TaskTiming
	from ..main.state import ConfigNames, NamedTask
	from ..v0.command import AnyParam, Command
	from ..v0.task import TaskNode


def to_list_response(
	tasks: Mapping[str, TaskNode],
	names: ConfigNames = UNCONFIGURED,
	timings: Mapping[CacheKey, TaskTiming] = {},
	*,
	expand: bool = False,
	commands: Mapping[str, Command] = {},
) -> wire.ListResponse:
	default = task_name(names.default)
	github_default = task_name(names.github)
	run_default = task_name(names.run_default)
	return wire.ListResponse(
		tasks=tuple(
			task_info(
				name,
				node,
				tasks,
				is_default=name == default,
				is_github_default=name == github_default,
				est=estimate(node, timings),
				expand=expand,
			)
			for name, node in sorted(tasks.items())
		),
		commands=tuple(
			wire.CommandInfo(
				name=name,
				help=command.help,
				command_preview=(to_expression if expand else partial(preview, tasks=tasks))(
					strip_agent_only_pipes(command_shape(command))
				),
				params=tuple(
					param_info(param, value) for param, value in surfaced_params(command).items()
				),
			)
			for name, command in sorted(commands.items())
		),
		default=default,
		github_default=github_default,
		run_default=run_default,
		warnings=ci_warnings(names.github or names.default),
	)


def task_name(task: NamedTask | None) -> str | None:
	return None if task is None else task.name


def ci_warnings(ci_task: NamedTask | None) -> tuple[str, ...]:
	return (
		(
			f"In CI, a bare `camas` runs {ci_task.name or 'a task without a name'}, which contains "
			"a nested project. That project can run other tasks here than in CI. To run the "
			"same tasks as there, call camas_run(as_github=true)",
		)
		if ci_task is not None and ci_task.nested
		else ()
	)


def task_info(
	name: str,
	node: TaskNode,
	tasks: Mapping[str, TaskNode],
	*,
	is_default: bool,
	is_github_default: bool,
	est: Estimate | None,
	expand: bool,
) -> wire.TaskInfo:
	info = wire.TaskInfo(
		name=name,
		help=node.help,
		command_preview=to_expression(expand_matrix(node)) if expand else preview(node, tasks),
		matrix_axes={axis: list(values) for axis, values in overridable_axes(node).items()},
		variants=None
		if (bundles := declared_variants(node)) is None
		else [dict(b) for b in bundles],
		is_default=is_default,
		is_github_default=is_github_default,
	)
	if est is None:
		return info
	return info.model_copy(
		update={
			"estimated_s": est.elapsed_s,
			"samples": est.samples,
			"slowest_leaf": est.slowest_leaf,
			"slowest_s": est.slowest_s,
		}
	)


def preview(node: TaskNode, tasks: Mapping[str, TaskNode]) -> str:
	"""
	>>> from camas import Parallel, Task
	>>> lint = Task("ruff check .", name="lint")
	>>> preview(Parallel(lint, "pytest", name="check"), {"lint": lint})
	'Parallel(lint, Task("pytest"), name="check")'
	"""
	return to_expression(
		node,
		lambda child: (
			reference(child.name)
			if child.name is not None and tasks.get(child.name) == child
			else preview(child, tasks)
		),
		env_values=False,
	)


def param_info(name: str, param: AnyParam) -> wire.ParamInfo:
	"""
	>>> from camas.v0.command import Param
	>>> param_info("chip", Param(str, "nrf52840", help="the chip"))
	ParamInfo(name='chip', type='str', required=False, default='nrf52840', help='the chip')
	>>> param_info("count", Param(int)).model_dump(exclude_none=True)
	{'name': 'count', 'type': 'int', 'required': True}
	"""
	return wire.ParamInfo.model_validate(
		{
			"name": name,
			"type": param.type.__name__,
			"required": isinstance(param.default, Required),
			"default": None if isinstance(param.default, Required) else param.default,
			"help": param.help,
		}
	)


def command_line(info: wire.CommandInfo) -> str:
	"""
	>>> info = wire.CommandInfo(name="flash", command_preview="probe-rs run")
	>>> command_line(info)
	'  flash  probe-rs run'
	>>> command_line(info.model_copy(update={
	...     "help": "Flash it",
	...     "params": (
	...         wire.ParamInfo(name="chip", type="str", required=True),
	...         wire.ParamInfo(name="speed", type="int", required=False, default=4000),
	...     ),
	... }))
	'  flash  Flash it  (params: chip: str, required; speed: int = 4000)'
	"""
	summary: Final = info.help if info.help is not None else info.command_preview
	params: Final = "; ".join(
		f"{p.name}: {p.type}, required" if p.required else f"{p.name}: {p.type} = {p.default!r}"
		for p in info.params
	)
	return f"  {info.name}  {summary}" + (f"  (params: {params})" if params else "")
