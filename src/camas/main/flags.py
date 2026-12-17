# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from ..core.matrix import overridable_axes
from ..core.params import Surface, spelled
from ..v0.command import surfaced_params
from .params import add_param_flags
from .parser import NODE_VERSION, RESERVED_FLAGS, is_reserved_axis, valued_flags

if TYPE_CHECKING:
	import argparse
	from collections.abc import Mapping, Sequence

	from ..v0.command import AnyParam, Command
	from ..v0.task import TaskNode


def version_after_name(head: Sequence[str]) -> bool:
	"""
	>>> version_after_name(["release", "--version", "1"]), version_after_name(["--version", "t"])
	(True, False)
	>>> version_after_name(["--jobs", "2", "t", "--version=1"]), version_after_name(["--version"])
	(True, False)
	>>> version_after_name(["--dry-run", "--effects", "--version"])
	False
	>>> version_after_name(["--version", "release", "--version=1"])
	False
	"""
	name: Final = name_index(head, 0)
	return (
		name is not None
		and not any(map(is_version_flag, head[:name]))
		and any(map(is_version_flag, head[name + 1 :]))
	)


def is_version_flag(token: str) -> bool:
	return token == "--version" or token.startswith("--version=")


def name_index(head: Sequence[str], start: int) -> int | None:
	if start >= len(head):
		return None
	if not head[start].startswith("-"):
		return start
	valued: Final = (
		head[start] in valued_flags()
		and start + 1 < len(head)
		and not head[start + 1].startswith("-")
	)
	return name_index(head, start + (2 if valued else 1))


def add_node_flags(
	parser: argparse.ArgumentParser,
	node: TaskNode | None,
	params: Mapping[str, AnyParam],
	*,
	node_version: bool,
) -> dict[str, tuple[str, ...]]:
	claimed: Final = {
		spelled(name, Surface.CLI) for name in (*params, *(() if node_version else (NODE_VERSION,)))
	}
	axes: Final = {
		name: values
		for name, values in (overridable_axes(node) if node is not None else {}).items()
		if not is_reserved_axis(name) and spelled(name, Surface.CLI) not in claimed
	}
	for name, values in axes.items():
		parser.add_argument(
			f"--{name}",
			dest=name,
			action="store",
			default=None,
			metavar="VAL[,VAL...]",
			help=f"override matrix axis {name!r} (current: {', '.join(values)})",
		)
	add_param_flags(
		parser, {name: p for name, p in params.items() if node_version or name != NODE_VERSION}
	)
	return axes


def reject_reserved_params(commands: Mapping[str, Command]) -> None:
	"""
	Raises:
		ValueError: when a Command's param is named after a camas flag other than `--version`.

	>>> from camas.v0.command import Command, Param
	>>> reject_reserved_params({"release": Command("r {version}", params={"version": Param(str)})})
	>>> reject_reserved_params({"flash": Command("f", params={"dry_run": Param(str, "")})})
	Traceback (most recent call last):
	    ...
	ValueError: command 'flash' param 'dry_run' clashes with camas's --dry-run flag; rename it
	"""
	clash: Final = next(
		(
			(name, param)
			for name, command in sorted(commands.items())
			for param in surfaced_params(command)
			if param != NODE_VERSION
			and spelled(param, Surface.CLI).removeprefix("--") in RESERVED_FLAGS
		),
		None,
	)
	if clash is not None:
		raise ValueError(
			f"command {clash[0]!r} param {clash[1]!r} clashes with camas's "
			f"{spelled(clash[1], Surface.CLI)} flag; rename it"
		)
