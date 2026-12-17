# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

"""A side-effectful action or interactive program."""

from __future__ import annotations

import builtins
import re
from collections import OrderedDict
from dataclasses import dataclass
from functools import reduce
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Generic, TypeAlias, TypeVar, cast, overload

from .task import Parallel, Pipe, ProjectRef, Sequential, Task, operands, without

if TYPE_CHECKING:
	from collections.abc import Mapping, Sequence


CommandTask: TypeAlias = "Task | Pipe | Sequential | Command"
"""A task a `Command` runs; an inner `Command` runs like a nested `Sequential`."""

CommandStep: TypeAlias = "str | tuple[str, ...] | CommandTask"
"""One task of a `Command`; a string or argv tuple becomes a `Task`."""

CommandNodes: TypeAlias = "CommandTask | str | Sequence[CommandTask]"
"""One task or a sequence of tasks, by the rules of `Nodes`."""

ParamValue: TypeAlias = str | int | float
"""A filled param's value."""

T = TypeVar("T", str, int, float)

NEVER_COMPOSES: Final = "a Command never composes into a task tree"

_EMPTY_ENV: Mapping[str, str] = MappingProxyType({})


@dataclass(frozen=True, slots=True)
class Required:
	"""The `default` of a param the CLI or MCP must fill.

	>>> Required() == REQUIRED
	True
	"""


REQUIRED: Final = Required()

ACCEPTED_VALUES: Final[Mapping[type, tuple[type, ...]]] = MappingProxyType(
	{str: (str,), int: (int,), float: (int, float)}
)


@dataclass(frozen=True, slots=True, init=False, repr=False)
class Param(Generic[T]):
	"""A typed value the CLI or MCP fills for a `Command`, substituted at `{name}`.

	>>> Param(str, "nrf52840", help="the target chip")
	Param(str, 'nrf52840', help='the target chip')
	>>> Param(int)
	Param(int)
	>>> Param(float, 1).default
	1.0
	>>> Param(int, "x")  # type: ignore[arg-type]  # ty: ignore[no-matching-overload]
	Traceback (most recent call last):
	    ...
	TypeError: a Param(int) default must be an int, got 'x'
	>>> Param(bool, True)
	Traceback (most recent call last):
	    ...
	TypeError: a Param type is str, int or float, not bool

	Raises:
		TypeError: when `type` is not `str`, `int` or `float`, or `default` does not match it.
	"""

	type: builtins.type[T]
	"""What a CLI token or MCP string parses with: `str`, `int` or `float`."""
	default: T | Required
	"""The value when none is given; without one, the param is required."""
	help: str | None
	"""A description of the param."""

	@overload
	def __init__(
		self: Param[str], type: builtins.type[str], *, help: str | None = None
	) -> None: ...
	@overload
	def __init__(
		self: Param[str], type: builtins.type[str], default: str, *, help: str | None = None
	) -> None: ...
	@overload
	def __init__(
		self: Param[int], type: builtins.type[int], *, help: str | None = None
	) -> None: ...
	@overload
	def __init__(
		self: Param[int], type: builtins.type[int], default: int, *, help: str | None = None
	) -> None: ...
	@overload
	def __init__(
		self: Param[float], type: builtins.type[float], *, help: str | None = None
	) -> None: ...
	@overload
	def __init__(
		self: Param[float], type: builtins.type[float], default: float, *, help: str | None = None
	) -> None: ...
	def __init__(
		self,
		type: builtins.type[str | int | float],
		default: ParamValue | Required = REQUIRED,
		*,
		help: str | None = None,
	) -> None:
		if type not in ACCEPTED_VALUES:
			raise TypeError(
				f"a Param type is str, int or float, not {getattr(type, '__name__', repr(type))}"
			)
		if (
			not isinstance(default, Required)
			and builtins.type(default) not in ACCEPTED_VALUES[type]
		):
			raise TypeError(
				f"a Param({type.__name__}) default must be {'an' if type is int else 'a'} "
				f"{type.__name__}, got {default!r}"
			)
		put = object.__setattr__
		put(self, "type", type)
		put(
			self,
			"default",
			float(default) if type is float and not isinstance(default, Required) else default,
		)
		put(self, "help", help)

	def __repr__(self) -> str:
		parts = (
			self.type.__name__,
			*([] if isinstance(self.default, Required) else [repr(self.default)]),
			*([f"help={self.help!r}"] if self.help is not None else []),
		)
		return f"Param({', '.join(parts)})"


AnyParam: TypeAlias = "Param[str] | Param[int] | Param[float]"
"""A `Param` of any value type."""

_NO_PARAMS: Mapping[str, AnyParam] = MappingProxyType({})

_PARAM_NAME: Final = re.compile(r"[^\W\d_]\w*")


def params_problem(params: Mapping[str, AnyParam]) -> str | None:
	"""
	>>> params_problem({"chip": Param(str), "speed": Param(int, 4000)})
	>>> params_problem({"my-chip": Param(str)})
	"a param name is a letter then letters, digits or _, not 'my-chip'"
	>>> params_problem({"_x": Param(str)})
	"a param name is a letter then letters, digits or _, not '_x'"
	>>> params_problem({"speed": Param(int, 4000), "chip": Param(str)})
	"required param 'chip' follows an optional one"
	"""
	misnamed: Final = next((name for name in params if not _PARAM_NAME.fullmatch(name)), None)
	if misnamed is not None:
		return f"a param name is a letter then letters, digits or _, not {misnamed!r}"
	required: Final = tuple(isinstance(param.default, Required) for param in params.values())
	return next(
		(
			f"required param {name!r} follows an optional one"
			for index, name in enumerate(params)
			if required[index] and not all(required[:index])
		),
		None,
	)


def task_problem(node: object) -> str | None:
	"""
	>>> task_problem(Sequential("build", Pipe("gen", "upper")))
	>>> task_problem(Sequential("a", Parallel("b", "c")))
	'a Command cannot hold a Parallel: its children would share one terminal'
	>>> task_problem(Sequential("t {X}", matrix={"X": ("1",)}))
	'a Command cannot fan out: matrix= and variants= expand to a Parallel'
	>>> from camas.v0.task import Project
	>>> task_problem(Sequential(Project("libs")))
	'a Command cannot hold a Project'
	>>> from camas.v0.task import Group
	>>> task_problem(Group("a"))
	'a Command holds Task, Pipe, Sequential and Command nodes, not Group'
	"""
	match node:
		case Task() | Command():
			return None
		case Parallel():
			return "a Command cannot hold a Parallel: its children would share one terminal"
		case (
			Sequential(matrix=None, variants=None, tasks=children)
			| Pipe(matrix=None, variants=None, tasks=children)
		):
			return next((p for p in map(task_problem, children) if p is not None), None)
		case Sequential() | Pipe():
			return "a Command cannot fan out: matrix= and variants= expand to a Parallel"
		case ProjectRef():
			return "a Command cannot hold a Project"
		case _:
			return (
				"a Command holds Task, Pipe, Sequential and Command nodes, "
				f"not {type(node).__name__}"
			)


def tasks_problem(tasks: tuple[CommandTask, ...]) -> str | None:
	"""
	>>> tasks_problem((Task("a"), Sequential("b")))
	>>> tasks_problem(())
	'a Command needs at least one task'
	"""
	if not tasks:
		return "a Command needs at least one task"
	return next((p for p in map(task_problem, tasks) if p is not None), None)


@dataclass(frozen=True, slots=True, init=False, repr=False)
class Command:
	"""A side-effectful action or interactive program, run attached to the terminal.

	>>> Command("cargo run --release")
	Command(tasks=(Task(cmd='cargo run --release', name=None, env={}, cwd=None),), name=None, env={}, cwd=None)
	>>> Command(("cargo", "run"), cwd="fw").cwd == Path("fw")
	True
	>>> Command(Task("build") + Task("flash")).tasks == (Sequential("build", "flash"),)
	True
	>>> Command("build", ("probe-rs", "run")).tasks == (Task("build"), Task(("probe-rs", "run")))
	True
	>>> Command(Parallel("a", "b"))  # type: ignore[arg-type]
	Traceback (most recent call last):
	    ...
	ValueError: a Command cannot hold a Parallel: its children would share one terminal
	>>> Command()
	Traceback (most recent call last):
	    ...
	ValueError: a Command needs at least one task
	>>> hash(Command("a", env={"K": "v"})) == hash(Command("a", env={"K": "v"}))
	True
	>>> dict(Command("probe-rs run --chip {chip}", params={"chip": Param(str, "nrf52840")}).params)
	{'chip': Param(str, 'nrf52840')}
	>>> chip = Param(str, help="target chip")
	>>> flash = Command("probe-rs run --chip {chip}", params={"chip": chip})
	>>> Command("cargo build --features {chip}", flash, params={"chip": chip}).tasks[1] == flash
	True
	>>> Command(flash, Command("cargo build --features {chip}", params={"chip": Param(str)}))
	Traceback (most recent call last):
	    ...
	ValueError: param 'chip' is declared by two different Param objects: declare one Param and pass it to every Command

	Raises:
		ValueError: when there are no tasks, a task holds a `Parallel`, a fan-out, or a
			`Project`, a param is misnamed or required after an optional one, or one name is
			declared by two different `Param` objects in the composed tree.
	"""

	tasks: tuple[CommandTask, ...]
	"""What runs in order, attached to the terminal; a string or argv tuple becomes a `Task`."""
	name: str | None
	"""Renames a module-level binding."""
	env: Mapping[str, str]
	"""Variables the tasks' leaves inherit."""
	cwd: Path | None
	"""A default working directory for the tasks' leaves."""
	help: str | None
	"""A description of the command."""
	params: Mapping[str, AnyParam]
	"""Typed values this Command fills in its own tasks, `env=` and `cwd=`; the CLI takes them
	by position in this order or by name, and an inner Command's only by name."""

	def __init__(
		self,
		*tasks: CommandStep,
		name: str | None = None,
		env: Mapping[str, str] = _EMPTY_ENV,
		cwd: str | Path | None = None,
		help: str | None = None,
		params: Mapping[str, AnyParam] = _NO_PARAMS,
	) -> None:
		coerced: Final = tuple(map(_as_task, tasks))
		problem: Final = (
			tasks_problem(coerced)
			or params_problem(params)
			or shared_params_problem(declared_params(params, coerced))
		)
		if problem is not None:
			raise ValueError(problem)
		put = object.__setattr__
		put(self, "tasks", coerced)
		put(self, "name", name)
		put(self, "env", env)
		put(self, "cwd", Path(cwd) if isinstance(cwd, str) else cwd)
		put(self, "help", help)
		put(self, "params", MappingProxyType(OrderedDict(params)))

	def __hash__(self) -> int:
		return hash(
			(
				self.tasks,
				self.name,
				tuple(sorted(self.env.items())),
				self.cwd,
				self.help,
				tuple(self.params.items()),
			)
		)

	def __repr__(self) -> str:
		parts = (
			f"tasks={self.tasks!r}",
			f"name={self.name!r}",
			f"env={dict(self.env)!r}",
			f"cwd={self.cwd!r}",
			*([f"help={self.help!r}"] if self.help is not None else []),
			*([f"params={dict(self.params)!r}"] if self.params else []),
		)
		return f"Command({', '.join(parts)})"

	def extend(self, nodes: CommandNodes) -> Command:
		"""This Command with `nodes` appended inside its scope.

		>>> Command("a", cwd="fw").extend((Task("b"), Task("c"))) == Command("a", "b", "c", cwd="fw")
		True
		>>> Command("a").extend(Command("b")).tasks[1] == Command("b")
		True
		>>> Command("a").extend(("b", "c"))
		Traceback (most recent call last):
		    ...
		TypeError: cannot compose 'b' from a sequence: a str there is ambiguous with a tuple command — pass Task((...)) for one command or Task(...) for each
		"""
		return _rebuilt(self, (*self.tasks, *_operand_tasks(nodes)))

	def remove(self, nodes: CommandNodes) -> Command:
		"""This Command without its direct tasks equal to one of `nodes`.

		>>> Command("a", "b", "a").remove("a") == Command("b")
		True
		>>> Command("a", "b").remove("c")
		Traceback (most recent call last):
		    ...
		ValueError: cannot remove Task(cmd='c', name=None, env={}, cwd=None): not a direct task
		>>> Command("a").remove("a")
		Traceback (most recent call last):
		    ...
		ValueError: a Command needs at least one task
		"""
		return _rebuilt(self, without(self.tasks, _operand_tasks(nodes), "task"))

	def __add__(self, other: CommandNodes) -> Command:
		"""Run `other` after this Command, extending a plain Command rather than nesting it.

		>>> Command("a") + "b" == Command("a", "b")
		True
		>>> Command("a", cwd="fw") + "b" == Command(Command("a", cwd="fw"), "b")
		True
		"""
		return (self if _plain(self) else Command(self)).extend(other)

	def __radd__(self, other: CommandNodes) -> Command:
		"""Run this Command after `other`.

		>>> Task("build") + Command("flash") == Command("build", Command("flash"))
		True
		>>> Parallel("a", "b") + Command("flash")
		Traceback (most recent call last):
		    ...
		ValueError: a Command cannot hold a Parallel: its children would share one terminal
		"""
		return Command(*_operand_tasks(other), self)

	def __sub__(self, other: CommandNodes) -> Command:
		return self.remove(other)


def _operand_tasks(nodes: object) -> tuple[CommandTask, ...]:
	return cast("tuple[CommandTask, ...]", operands(nodes, Command))


def _plain(command: Command) -> bool:
	return (
		command.name is None
		and not command.env
		and command.cwd is None
		and command.help is None
		and not command.params
	)


def _rebuilt(command: Command, tasks: tuple[CommandTask, ...]) -> Command:
	return retasked(command, tasks, name=command.name, cwd=command.cwd)


def _as_task(step: CommandStep) -> CommandTask:
	return Task(step) if isinstance(step, (str, tuple)) else step


def retasked(
	command: Command, tasks: tuple[CommandTask, ...], *, name: str | None, cwd: Path | None
) -> Command:
	"""
	>>> retasked(Command("a", params={"x": Param(str)}), (Task("b"),), name="n", cwd=None)
	Command(tasks=(Task(cmd='b', name=None, env={}, cwd=None),), name='n', env={}, cwd=None, params={'x': Param(str)})
	"""
	return Command(
		*tasks, name=name, env=command.env, cwd=cwd, help=command.help, params=command.params
	)


def surfaced_params(command: Command) -> Mapping[str, AnyParam]:
	"""The params a Command takes on the CLI or over MCP: its own, then its inner Commands'.

	>>> chip = Param(str)
	>>> ship = Command(Command("probe-rs run --chip {chip}", params={"chip": chip}), "pytest hil")
	>>> dict(ship.params), dict(surfaced_params(ship))
	({}, {'chip': Param(str)})
	"""
	return MappingProxyType(dict(declared_params(command.params, command.tasks)))


def declared_params(
	params: Mapping[str, AnyParam], tasks: tuple[CommandTask, ...]
) -> tuple[tuple[str, AnyParam], ...]:
	return (
		*params.items(),
		*(pair for command in inner_commands(tasks) for pair in command.params.items()),
	)


def inner_commands(tasks: tuple[CommandTask, ...]) -> tuple[Command, ...]:
	"""Every Command among `tasks` at any depth, in walk order, each object once.

	>>> flash = Command("probe-rs run")
	>>> inner_commands((flash, Command(flash, flash))) == (flash, Command(flash, flash))
	True
	"""
	return tuple(reduce(_visited, _commands(tasks), dict[int, Command]()).values())


def _visited(seen: dict[int, Command], command: Command) -> dict[int, Command]:
	if id(command) in seen:
		return seen
	return reduce(_visited, _commands(command.tasks), {**seen, id(command): command})


def _commands(tasks: tuple[CommandTask, ...]) -> tuple[Command, ...]:
	return tuple(task for task in tasks if isinstance(task, Command))


def shared_params_problem(declared: tuple[tuple[str, AnyParam], ...]) -> str | None:
	"""
	>>> chip = Param(str)
	>>> shared_params_problem((("chip", chip), ("chip", chip)))
	>>> shared_params_problem((("chip", chip), ("chip", Param(str))))
	"param 'chip' is declared by two different Param objects: declare one Param and pass it to every Command"
	"""
	first: Final = dict(reversed(declared))
	return next(
		(
			f"param {name!r} is declared by two different Param objects: declare one Param and "
			"pass it to every Command"
			for name, param in declared
			if param is not first[name]
		),
		None,
	)
