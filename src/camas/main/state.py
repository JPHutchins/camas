# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins
from __future__ import annotations

from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Final, NamedTuple, TypeAlias

if TYPE_CHECKING:
	from collections.abc import Mapping
	from pathlib import Path

	from ..v0.command import Command
	from ..v0.config import Config
	from ..v0.effect import Effect
	from ..v0.task import TaskNode


class NamedTask(NamedTuple):
	name: str | None
	"""What `camas_run` takes for the task; `None` when no variable holds it."""
	nested: bool
	"""Whether the task contains a `Project`."""


class ConfigNames(NamedTuple):
	"""The tasks of `Config` by name; `None` for one that isn't configured."""

	default: NamedTask | None = None
	github: NamedTask | None = None
	check: NamedTask | None = None
	run_default: NamedTask | None = None

	def bare(self, *, github: bool) -> str | None:
		"""
		>>> names = ConfigNames(NamedTask("all", nested=False), NamedTask(None, nested=True))
		>>> names.bare(github=False), names.bare(github=True)
		('all', None)
		"""
		task = (self.github or self.default) if github else self.default
		return None if task is None else task.name


UNCONFIGURED: Final = ConfigNames()


class LoadOk(NamedTuple):
	tasks: Mapping[str, TaskNode]
	source: Path | None
	scope_effects: Mapping[str, type[Effect[Any]]]
	config: Config | None = None
	naming_warnings: tuple[str, ...] = ()
	commands: Mapping[str, Command] = MappingProxyType({})
	config_names: ConfigNames = UNCONFIGURED


class LoadErr(NamedTuple):
	source: Path
	exception: Exception


TasksState: TypeAlias = LoadOk | LoadErr


EMPTY_STATE: Final = LoadOk(
	tasks=MappingProxyType({}),
	source=None,
	scope_effects=MappingProxyType({}),
)
