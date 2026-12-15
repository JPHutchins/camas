# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

from typing import TYPE_CHECKING

from ..core.gate import strip_agent_only_pipes
from ..core.matrix import declared_variants, expand_matrix, overridable_axes
from ..core.timings import estimate
from ..main.expression import to_expression
from . import wire

if TYPE_CHECKING:
	from collections.abc import Mapping

	from ..core.timings import CacheKey, Estimate, TaskTiming
	from ..v0.command import Command
	from ..v0.config import Config
	from ..v0.task import TaskNode


def to_list_response(
	tasks: Mapping[str, TaskNode],
	config: Config | None,
	timings: Mapping[CacheKey, TaskTiming] = {},
	*,
	expand: bool = False,
	commands: Mapping[str, Command] = {},
) -> wire.ListResponse:
	default = task_name(config.default_task) if config is not None else None
	github_default = task_name(config.github_task) if config is not None else None
	run_default = task_name(config.run_default()) if config is not None else None
	return wire.ListResponse(
		tasks=tuple(
			task_info(
				name,
				node,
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
				command_preview=to_expression(strip_agent_only_pipes(command.body)),
			)
			for name, command in sorted(commands.items())
		),
		default=default,
		github_default=github_default,
		run_default=run_default,
	)


def task_name(node: TaskNode | None) -> str | None:
	return node.name if node is not None else None


def task_info(
	name: str,
	node: TaskNode,
	*,
	is_default: bool,
	is_github_default: bool,
	est: Estimate | None,
	expand: bool,
) -> wire.TaskInfo:
	info = wire.TaskInfo(
		name=name,
		help=node.help,
		command_preview=to_expression(expand_matrix(node) if expand else node),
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
