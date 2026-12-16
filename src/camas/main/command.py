# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import ast
import re
import sys
from contextlib import suppress
from typing import TYPE_CHECKING, Final, NoReturn

if sys.version_info >= (3, 11):
	from typing import assert_never
else:  # pragma: no cover
	from typing_extensions import assert_never

from ..core.attached import Exited, Signaled, die_of, run_attached, scoped_body
from ..core.color import BOLD_CYAN, CAMAS_VIOLET
from ..core.gate import strip_agent_only_pipes
from ..core.params import Surface, spelled, substituted
from ..core.render import color_on, print_tree
from ..core.scope import PATHS_TOKEN, with_default_paths
from ..core.traversal import flatten_leaves
from ..v0.task import Task
from .argv import apply_passthrough
from .color import maybe_color
from .format import colorize_summary, task_summary
from .params import PARAM_DEST, cli_values, params_listing, usage_params

if TYPE_CHECKING:
	import argparse
	from collections.abc import Collection, Mapping, Sequence
	from pathlib import Path

	from ..core.attached import Outcome
	from ..v0.command import Command, ParamValue
	from ..v0.task import TaskNode


PLACEHOLDER: Final = re.compile(r"\{\w+\}")

SHELL_UNEXPANDED_PLACEHOLDER: Final = re.compile(r"(?<!\$)\{\w+\}")

SHELL_EXPANDED_PLACEHOLDER: Final = re.compile(r"(?<!\\)\$(\{\w+\})")

TOLERATED_ARGUMENTS: Final = frozenset({"expression", "dry_run", "verbose"})


def command_name(token: str, commands: Mapping[str, Command]) -> str | None:
	"""
	>>> from camas.v0.command import Command
	>>> command_name("flash-board", {"flash_board": Command("x")}), command_name("lint", {})
	('flash_board', None)
	"""
	return next((name for name in (token, token.replace("-", "_")) if name in commands), None)


def run_command_cli(
	command: Command,
	args: argparse.Namespace,
	extras: Sequence[str],
	passthrough: tuple[str, ...],
	*,
	parser: argparse.ArgumentParser,
	axes: Collection[str],
	base: Path | None,
) -> NoReturn:
	refused: Final = refused_flag(args, parser, axes)
	if refused is not None:
		print(f"error: {refused} does not apply to a Command", file=sys.stderr)
		sys.exit(2)
	try:
		node: Final = command_node(
			command, passthrough, cli_values(args.expression, command, args, extras)
		)
	except ValueError as e:
		print(f"error: {e}", file=sys.stderr)
		sys.exit(2)
	if args.dry_run:
		print_tree(node, show_cmd=True)
		sys.exit(0)
	exit_with(run_attached(node, base))


def refused_flag(
	args: argparse.Namespace, parser: argparse.ArgumentParser, axes: Collection[str]
) -> str | None:
	"""
	>>> from camas.main.parser import build_parser
	>>> parser = build_parser()
	>>> refused_flag(parser.parse_args(["flash", "--dry-run", "--verbose"]), parser, ())
	>>> refused_flag(parser.parse_args(["flash", "--github-matrix=auto"]), parser, ())
	'--github-matrix'
	"""
	return next(
		(
			f"--{dest}" if dest in axes else spelled(dest, Surface.CLI)
			for dest, value in vars(args).items()
			if dest not in TOLERATED_ARGUMENTS
			and not dest.startswith(PARAM_DEST)
			and value != parser.get_default(dest)
		),
		None,
	)


def composed_command(expression: str, commands: Collection[str]) -> str | None:
	"""
	>>> composed_command("lint | fw.flash", {"fw.flash"}), composed_command('Task("flash")', {"flash"})
	('fw.flash', None)
	>>> composed_command("Parallel(lint, fw.flash-board)", {"fw.flash_board"})
	'fw.flash_board'
	"""
	with suppress(SyntaxError):
		return next(
			(
				ref
				for node in ast.walk(ast.parse(expression, mode="eval"))
				if isinstance(node, ast.Name | ast.Attribute | ast.BinOp)
				and (ref := ast.unparse(node).replace(" - ", "_")) in commands
			),
			None,
		)
	return None


def command_node(
	command: Command, passthrough: tuple[str, ...], values: Mapping[str, ParamValue]
) -> TaskNode:
	"""
	>>> from camas.v0.command import Command
	>>> from camas.v0.task import Pipe
	>>> command_node(Command("pytest"), ("-x",), {})
	Task(cmd='pytest -x', name=None, env={}, cwd=None)
	>>> command_node(Command(Pipe("lint", "sarif", agent_only=True)), (), {}) == Pipe("lint")
	True
	>>> command_node(Command("flash {paths} --chip {chip}"), ("-v",), {"chip": "a b"})
	Task(cmd=('flash', '.', '--chip', 'a b', '-v'), name=None, env={}, cwd=None)
	"""
	scoped: Final = substituted(with_default_paths(collapsed_body(command)), values)
	return apply_passthrough(scoped, passthrough) if passthrough else scoped


def collapsed_body(command: Command) -> TaskNode:
	"""
	>>> from camas.v0.command import Command
	>>> from camas.v0.task import Pipe
	>>> collapsed_body(Command(Pipe("lint", "sarif", agent_only=True))) == Pipe("lint")
	True
	"""
	return strip_agent_only_pipes(scoped_body(command))


def exit_with(outcome: Outcome) -> NoReturn:
	match outcome:
		case Exited(code=code):
			sys.exit(code)
		case Signaled(signum=signum):
			die_of(signum)
		case _:
			assert_never(outcome)


def print_command_help(name: str, command: Command) -> None:
	passthrough: Final = " [-- ARG ...]" if isinstance(command.body, Task) else ""
	print(f"usage: camas {name} [-h] [--dry-run]{usage_params(command.params)}{passthrough}")
	if command.help is not None:
		print()
		print(command.help)
	for line in ("", *params_listing(command.params)) if command.params else ():
		print(line)
	print()
	print_tree(collapsed_body(command), show_cmd=True)


def print_command_trees(commands: Mapping[str, Command]) -> None:
	if commands:
		print(maybe_color("Commands:", CAMAS_VIOLET, color_on()))
	for name, command in sorted(commands.items()):
		print()
		print(maybe_color(name, BOLD_CYAN, color_on()))
		print_tree(collapsed_body(command), show_cmd=True)


def format_command_listing(commands: Mapping[str, Command], color: bool) -> str:
	"""
	>>> from camas.v0.command import Command
	>>> print(format_command_listing({"flash": Command("probe-rs run", help="Flash the board")}, color=False))
	Commands:
	  flash  Flash the board
	>>> format_command_listing({}, color=False)
	''
	"""
	if not commands:
		return ""
	width: Final = max(map(len, commands))
	return "\n".join(
		(
			maybe_color("Commands:", CAMAS_VIOLET, color),
			*(
				f"  {maybe_color(name.ljust(width), BOLD_CYAN, color)}  {summary(command, color)}"
				for name, command in sorted(commands.items())
			),
		)
	)


def summary(command: Command, color: bool) -> str:
	"""
	>>> from camas.v0.command import Command
	>>> from camas.v0.task import Pipe
	>>> summary(Command(Task("build") + Pipe("gen", Task(("probe-rs", "run")))), color=False)
	'build, gen | probe-rs run'
	>>> summary(Command(Pipe("lint", "sarif", agent_only=True)), color=False)
	'lint'
	"""
	if command.help is not None:
		return command.help
	return colorize_summary(task_summary(strip_agent_only_pipes(command.body), frozenset()), color)


def placeholder_warnings(commands: Mapping[str, Command]) -> tuple[str, ...]:
	r"""
	>>> from camas.v0.command import Command, Param
	>>> placeholder_warnings({"flash": Command("probe-rs run --chip {CHIP} {paths}")})
	("command 'flash' runs {CHIP} literally: declare it in params= to fill it",)
	>>> placeholder_warnings({"flash": Command("probe-rs run", env={"PROBE": "{PROBE}"})})
	("command 'flash' runs {PROBE} literally: declare it in params= to fill it",)
	>>> placeholder_warnings({"flash": Command("sh -c 'cd ${HOME}'", cwd="boards/{CHIP}")})
	("command 'flash' runs {CHIP} literally: declare it in params= to fill it",)
	>>> placeholder_warnings({"flash": Command("probe-rs run", env={"PROBE": "${PROBE}"})})
	("command 'flash' runs {PROBE} literally: declare it in params= to fill it",)
	>>> from camas.v0.task import Pipe
	>>> placeholder_warnings({"report": Command(Pipe("lint", "conv {CHIP}", agent_only=True))})
	()
	>>> placeholder_warnings(
	...     {"flash": Command("probe-rs --chip {chip}", params={"chip": Param(str), "speed": Param(int, 1)})}
	... )
	("command 'flash' declares param 'speed' but its body never uses {speed}",)
	>>> placeholder_warnings({"echo": Command("sh -c 'echo ${x}'", params={"x": Param(str)})})
	("command 'echo' writes param 'x' as ${x}, so its value follows a literal $",)
	>>> placeholder_warnings({"echo": Command("sh -c 'echo ${x} {x}'", params={"x": Param(str)})})
	("command 'echo' writes param 'x' as ${x}, so its value follows a literal $",)
	>>> placeholder_warnings({"echo": Command("echo '$'{x}", params={"x": Param(str)})})
	()
	>>> placeholder_warnings({"echo": Command("sh -c 'echo \\${x}'", params={"x": Param(str)})})
	()
	>>> placeholder_warnings({"cd": Command("sh -c 'cd ${HOME}'")})
	()
	>>> placeholder_warnings({"cd": Command("cd", env={"X": "${x}"}, params={"x": Param(str)})})
	()
	"""
	return tuple(
		warning
		for name, command in sorted(commands.items())
		for warning in command_placeholder_warnings(name, command, *scanned_texts(command))
	)


def command_placeholder_warnings(
	name: str, command: Command, cmd_text: str, unexpanded_texts: Sequence[str]
) -> tuple[str, ...]:
	unexpanded: Final = {token for text in unexpanded_texts for token in PLACEHOLDER.findall(text)}
	declared: Final = {f"{{{param}}}" for param in command.params}
	used: Final = {*PLACEHOLDER.findall(cmd_text), *unexpanded}
	dollar_written: Final = set(SHELL_EXPANDED_PLACEHOLDER.findall(cmd_text))
	return (
		*(
			f"command {name!r} runs {token} literally: declare it in params= to fill it"
			for token in sorted(
				{*SHELL_UNEXPANDED_PLACEHOLDER.findall(cmd_text), *unexpanded}
				- {PATHS_TOKEN, *declared}
			)
		),
		*(
			f"command {name!r} declares param {param!r} but its body never uses {{{param}}}"
			for param in command.params
			if f"{{{param}}}" not in used
		),
		*(
			f"command {name!r} writes param {param!r} as ${{{param}}}, so its value follows a literal $"
			for param in command.params
			if f"{{{param}}}" in dollar_written
		),
	)


def scanned_texts(command: Command) -> tuple[str, tuple[str, ...]]:
	body: Final = collapsed_body(command)
	return task_summary(body, frozenset()), (
		*(value for info in flatten_leaves(body) for value in info.task.env.values()),
		*(str(info.task.cwd) for info in flatten_leaves(body) if info.task.cwd is not None),
	)
