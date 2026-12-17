# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import ast
import re
import sys
from collections import Counter
from contextlib import suppress
from functools import partial, reduce
from typing import TYPE_CHECKING, Final, NamedTuple, NoReturn, cast

if sys.version_info >= (3, 11):
	from typing import assert_never
else:  # pragma: no cover
	from typing_extensions import assert_never

from ..core.attached import (
	Exited,
	Signaled,
	command_root,
	command_shape,
	die_of,
	run_attached,
	scoped_tasks,
)
from ..core.color import BOLD_CYAN, CAMAS_VIOLET
from ..core.gate import strip_agent_only_pipes
from ..core.matrix import expand_matrix
from ..core.params import (
	Surface,
	Text,
	spelled,
	substituted,
	substituted_cwd,
	substituted_env,
)
from ..core.render import color_on, print_tree
from ..core.scope import PATHS_TOKEN, with_default_paths
from ..core.traversal import flatten_leaves
from ..v0.command import Command, surfaced_params
from ..v0.task import Sequential, Task
from .argv import apply_passthrough
from .color import maybe_color
from .format import colorize_summary, task_summary
from .params import PARAM_DEST, cli_values, params_listing, usage_params

if TYPE_CHECKING:
	import argparse
	from collections.abc import Callable, Collection, Mapping, Sequence
	from pathlib import Path

	from ..core.attached import Outcome
	from ..v0.command import CommandTask, ParamValue
	from ..v0.task import TaskNode


PLACEHOLDER: Final = re.compile(r"\{\w+\}")

SHELL_UNEXPANDED_PLACEHOLDER: Final = re.compile(r"(?<!\$)\{\w+\}")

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
	>>> from camas.v0.command import Param
	>>> flash = Command("flash {paths} --chip {chip}", params={"chip": Param(str)})
	>>> command_node(flash, ("-v",), {"chip": "a b"})
	Task(cmd=('flash', '.', '--chip', 'a b', '-v'), name=None, env={}, cwd=None)
	>>> command_node(Command(Command("pytest")), ("-x",), {})
	Task(cmd='pytest -x', name=None, env={}, cwd=None)
	"""
	scoped: Final = scoped_tasks(filled_command(command, values))
	return apply_passthrough(scoped, passthrough) if passthrough else scoped


def filled_command(
	command: Command,
	values: Mapping[str, ParamValue],
	inherited_cwd: Path | None = None,
	memo: dict[tuple[int, Path | None], Command] | None = None,
) -> Command:
	"""This Command with each scope filled by its own params: its tasks, `env=` and `cwd=`.

	>>> from camas.v0.command import Param
	>>> x = Param(str)
	>>> inner = Command("probe {x} {y}", env={"I": "{x}"})
	>>> outer = Command(inner, "run {x}", env={"K": "{x}"}, cwd="b/{x}", params={"x": x})
	>>> filled = filled_command(outer, {"x": "{y}"})
	>>> filled.tasks[0].tasks[0].cmd, filled.tasks[1].cmd, dict(filled.env), filled.cwd.as_posix()  # type: ignore[union-attr]
	('probe {x} {y}', ('run', '{y}'), {'K': '{y}'}, 'b/{y}')
	>>> scoped = Command(Command(Task("ruff check {paths}", paths="fw/src")), cwd="fw")
	>>> filled_command(scoped, {}).tasks[0].tasks[0].cmd  # type: ignore[union-attr]
	'ruff check src'
	>>> shared = Command("probe")
	>>> twice = filled_command(Command(shared, shared), {})
	>>> twice.tasks[0] is twice.tasks[1]
	True
	"""
	seen: Final[dict[tuple[int, Path | None], Command]] = {} if memo is None else memo
	key: Final = (id(command), inherited_cwd)
	if key not in seen:
		seen[key] = _filled_command(command, values, inherited_cwd, seen)
	return seen[key]


def _filled_command(
	command: Command,
	values: Mapping[str, ParamValue],
	inherited_cwd: Path | None,
	seen: dict[tuple[int, Path | None], Command],
) -> Command:
	own: Final = {name: values[name] for name in command.params if name in values}
	texts: Final = {name: str(value) for name, value in own.items()}
	cwd: Final = substituted_cwd(command.cwd, texts)
	effective_cwd: Final = cwd if cwd is not None else inherited_cwd
	return Command(
		*(
			filled_command(task, values, effective_cwd, seen)
			if isinstance(task, Command)
			else filled_task(task, own, effective_cwd)
			for task in command.tasks
		),
		name=command.name,
		env=substituted_env(command.env, texts),
		cwd=cwd,
		help=command.help,
		params=command.params,
	)


def filled_task(
	task: TaskNode, own: Mapping[str, ParamValue], effective_cwd: Path | None
) -> CommandTask:
	"""
	>>> from pathlib import Path
	>>> filled_task(Task("ruff {paths} {x}", paths="fw/src"), {"x": "{paths}"}, Path("fw")).cmd
	('ruff', 'src', '{paths}')
	>>> filled_task(Task("probe", cwd="b/{x}"), {"x": "1"}, Path("d/{x}")).cwd.as_posix()  # type: ignore[union-attr]
	'b/1'
	>>> filled_task(Task("probe"), {"x": "1"}, Path("d/{x}")).cwd.as_posix()  # type: ignore[union-attr]
	'd/{x}'
	"""
	at_own_cwd: Final = substituted(expand_matrix(task), own, frozenset({Text.CWD}))
	return cast(
		"CommandTask",
		substituted(
			with_default_paths(
				strip_agent_only_pipes(expand_matrix(at_own_cwd, None, effective_cwd))
			),
			own,
			frozenset({Text.ARGV, Text.ENV}),
		),
	)


def collapsed_tasks(command: Command) -> TaskNode:
	"""
	>>> from camas.v0.command import Command
	>>> from camas.v0.task import Pipe
	>>> collapsed_tasks(Command(Pipe("lint", "sarif", agent_only=True))) == Pipe("lint")
	True
	"""
	return strip_agent_only_pipes(scoped_tasks(command))


def exit_with(outcome: Outcome) -> NoReturn:
	match outcome:
		case Exited(code=code):
			sys.exit(code)
		case Signaled(signum=signum):
			die_of(signum)
		case _:
			assert_never(outcome)


def print_command_help(name: str, command: Command) -> None:
	root: Final = command_root(command)
	passthrough: Final = " [-- ARG ...]" if isinstance(root, Task) else ""
	params: Final = surfaced_params(command)
	print(
		f"usage: camas {name} [-h] [--dry-run]{usage_params(params, command.params)}{passthrough}"
	)
	if command.help is not None:
		print()
		print(command.help)
	for line in ("", *params_listing(params, command.params)) if params else ():
		print(line)
	print()
	print_tree(strip_agent_only_pipes(expand_matrix(root, command.env, command.cwd)), show_cmd=True)


def print_command_trees(commands: Mapping[str, Command]) -> None:
	if commands:
		print(maybe_color("Commands:", CAMAS_VIOLET, color_on()))
	for name, command in sorted(commands.items()):
		print()
		print(maybe_color(name, BOLD_CYAN, color_on()))
		print_tree(collapsed_tasks(command), show_cmd=True)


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
	labels: Final = frozenset(command.name for command in commands.values() if command.name)
	return "\n".join(
		(
			maybe_color("Commands:", CAMAS_VIOLET, color),
			*(
				f"  {maybe_color(name.ljust(width), BOLD_CYAN, color)}  "
				f"{summary(command, color, labels)}"
				for name, command in sorted(commands.items())
			),
		)
	)


def summary(command: Command, color: bool, labels: frozenset[str] = frozenset()) -> str:
	"""
	>>> from camas.v0.command import Command
	>>> from camas.v0.task import Pipe
	>>> summary(Command(Task("build") + Pipe("gen", Task(("probe-rs", "run")))), color=False)
	'build, gen | probe-rs run'
	>>> summary(Command(Pipe("lint", "sarif", agent_only=True)), color=False)
	'lint'
	>>> summary(Command(Command("probe-rs run", name="flash"), "pytest"), False, frozenset({"flash"}))
	'flash, pytest'
	>>> summary(Command(Command("probe-rs run", name="flash"), name="ship"), False, frozenset({"flash"}))
	'flash'
	"""
	if command.help is not None:
		return command.help
	shape: Final = command_shape(command)
	match command.tasks:
		case (Command(name=str()),):
			listed: TaskNode = Sequential(shape, name=command.name)
		case _:
			listed = shape
	return colorize_summary(task_summary(strip_agent_only_pipes(listed), labels), color)


def placeholder_warnings(commands: Mapping[str, Command]) -> tuple[str, ...]:
	"""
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
	("command 'flash' declares param 'speed' but its tasks never use {speed}",)
	>>> placeholder_warnings({"echo": Command("sh -c 'echo ${x}'", params={"x": Param(str)})})
	()
	>>> chip = Param(str)
	>>> flash = Command("probe-rs run --chip {chip}", params={"chip": chip})
	>>> placeholder_warnings({"ship": Command(flash, "pytest {board}", params={"chip": chip})})
	("command 'ship' runs {board} literally: declare it in params= to fill it",)
	>>> placeholder_warnings({"ship": Command(Command("flash {chip}"), "pytest")})
	("command 'ship' runs {chip} literally: declare it in the params= of the inner Command that runs it",)
	>>> placeholder_warnings({"flash": flash, "ship": Command(flash, "pytest {chip}")})
	("command 'ship' runs {chip} literally: declare it in params= to fill it",)
	>>> bare = Command("probe-rs run --chip {chip}")
	>>> from camas.main.tasks import name_scope_commands
	>>> placeholder_warnings(name_scope_commands({"flash": bare, "ship": Command(bare, "pytest")}))
	("command 'flash' runs {chip} literally: declare it in params= to fill it",)
	"""
	names: Final = Counter(command.name for command in commands.values() if command.name)
	keys: Final = {
		command.name: key
		for key, command in commands.items()
		if command.name and names[command.name] == 1
	}
	scopes: Final = reduce(
		lambda seen, root: warning_scopes(root, keys, seen),
		(WarningScope(key, command, inner=False) for key, command in sorted(commands.items())),
		dict[tuple[int, str, bool], WarningScope](),
	)
	return tuple(
		dict.fromkeys(
			warning
			for scope in scopes.values()
			for warning in command_placeholder_warnings(
				scope.label, scope.command, *scanned_texts(scope.command), inner=scope.inner
			)
		)
	)


class WarningScope(NamedTuple):
	label: str
	command: Command
	inner: bool


def warning_scopes(
	scope: WarningScope,
	keys: Mapping[str, str],
	seen: dict[tuple[int, str, bool], WarningScope],
) -> dict[tuple[int, str, bool], WarningScope]:
	"""`seen` and every scope reachable from `scope`, each Command once per label: an inner
	Command goes under the one key its name is listed under in `keys`, else under `label`.

	>>> listed = Command("probe {x}", name="flash")
	>>> unlisted = Command("run {y}", name="helper")
	>>> scopes = warning_scopes(WarningScope("ship", Command(listed, unlisted, unlisted), False), {"flash": "f"}, {})
	>>> [(scope.label, scope.command.name, scope.inner) for scope in scopes.values()]
	[('ship', None, False), ('f', 'flash', False), ('ship', 'helper', True)]
	"""
	identity: Final = (id(scope.command), scope.label, scope.inner)
	if identity in seen:
		return seen
	return reduce(
		lambda visited, child: warning_scopes(child, keys, visited),
		(
			WarningScope(keys[task.name], task, inner=False)
			if task.name is not None and task.name in keys
			else WarningScope(scope.label, task, inner=True)
			for task in scope.command.tasks
			if isinstance(task, Command)
		),
		{**seen, identity: scope},
	)


def command_placeholder_warnings(
	name: str, command: Command, cmd_text: str, unexpanded_texts: Sequence[str], *, inner: bool
) -> tuple[str, ...]:
	"""
	>>> from camas.v0.command import Param
	>>> command_placeholder_warnings("ship", Command("run", params={"x": Param(str)}), "run", (), inner=True)
	("command 'ship' has an inner Command that declares param 'x' but never uses {x}",)
	"""
	unexpanded: Final = {token for text in unexpanded_texts for token in PLACEHOLDER.findall(text)}
	declared: Final = {f"{{{param}}}" for param in command.params}
	used: Final = {
		*PLACEHOLDER.findall(cmd_text),
		*unexpanded,
		*(
			f"{{{param}}}"
			for task in command.tasks
			if isinstance(task, Command)
			for param in surfaced_params(task)
		),
	}
	return (
		*(
			f"command {name!r} runs {token} literally: "
			+ (
				"declare it in the params= of the inner Command that runs it"
				if inner
				else "declare it in params= to fill it"
			)
			for token in sorted(
				{*SHELL_UNEXPANDED_PLACEHOLDER.findall(cmd_text), *unexpanded}
				- {PATHS_TOKEN, *declared}
			)
		),
		*(
			(
				f"command {name!r} has an inner Command that declares param {param!r} "
				f"but never uses {{{param}}}"
				if inner
				else f"command {name!r} declares param {param!r} but its tasks never use {{{param}}}"
			)
			for param in command.params
			if f"{{{param}}}" not in used
		),
	)


def scanned_texts(command: Command) -> tuple[str, tuple[str, ...]]:
	own: Final = tuple(
		strip_agent_only_pipes(expand_matrix(task))
		for task in command.tasks
		if not isinstance(task, Command)
	)
	leaves: Final = own_leaves(command)
	return " ".join(task_summary(task, frozenset()) for task in own), (
		*reaching_scope_texts(command),
		*(value for leaf in leaves for value in leaf.env.values()),
		*(str(leaf.cwd) for leaf in leaves if leaf.cwd is not None),
	)


def reaching_scope_texts(command: Command) -> tuple[str, ...]:
	"""A Command's own `env=` values and `cwd=` that some leaf runs with.

	>>> placeholder_warnings({"c": Command(Task("run", env={"K": "ok"}), env={"K": "{x}"})})
	()
	>>> placeholder_warnings({"c": Command(Task("run", cwd="ok"), cwd="{x}")})
	()
	>>> reaching_scope_texts(Command(Task("a", env={"K": "ok"}), "b", env={"K": "{x}"}, cwd="{y}"))
	('{x}', '{y}')
	>>> reaching_scope_texts(Command(Command("a", env={"K": "in"}), env={"K": "{x}"}))
	()
	"""
	return (
		*(
			value
			for key, value in command.env.items()
			if any(
				key not in leaf.env
				for scope in open_scopes(command, partial(sets_env, key))
				for leaf in own_leaves(scope)
			)
		),
		*(
			(str(command.cwd),)
			if command.cwd is not None
			and any(
				leaf.cwd is None
				for scope in open_scopes(command, lambda inner: inner.cwd is not None)
				for leaf in own_leaves(scope)
			)
			else ()
		),
	)


def sets_env(key: str, command: Command) -> bool:
	return key in command.env


def open_scopes(command: Command, closes: Callable[[Command], bool]) -> tuple[Command, ...]:
	"""`command` and each distinct inner Command reached without passing one that `closes`.

	>>> inner = Command("a")
	>>> open_scopes(Command(inner, inner, Command("b", cwd="x")), lambda c: c.cwd is not None)[1] is inner
	True
	"""
	return tuple(_open_scopes(command, closes, {}).values())


def _open_scopes(
	command: Command, closes: Callable[[Command], bool], seen: dict[int, Command]
) -> dict[int, Command]:
	if id(command) in seen:
		return seen
	return reduce(
		lambda visited, inner: _open_scopes(inner, closes, visited),
		(task for task in command.tasks if isinstance(task, Command) and not closes(task)),
		{**seen, id(command): command},
	)


def own_leaves(command: Command) -> tuple[Task, ...]:
	return tuple(
		info.task
		for task in command.tasks
		if not isinstance(task, Command)
		for info in flatten_leaves(strip_agent_only_pipes(expand_matrix(task)))
	)
