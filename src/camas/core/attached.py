# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

"""Run a Command attached to the terminal."""

from __future__ import annotations

import dataclasses
import os
import signal
import subprocess
import sys
from contextlib import contextmanager, suppress
from functools import partial
from typing import TYPE_CHECKING, Final, NamedTuple, NoReturn, TypeAlias

if sys.version_info >= (3, 11):
	from typing import assert_never
else:  # pragma: no cover
	from typing_extensions import assert_never

from ..v0.command import Command, task_problem
from ..v0.completion import NOT_FOUND_RC
from ..v0.task import STAGE_MESSAGE, Parallel, Pipe, Sequential, Task, rebuilt
from .execution import (
	UnstartableCommandError,
	command_argv,
	inherited_env,
	spawn_argv,
	spawn_cwd,
	start_error_message,
)
from .matrix import expand_matrix

if TYPE_CHECKING:
	from collections.abc import Callable, Generator, Sequence
	from pathlib import Path
	from types import FrameType

	from ..v0.task import TaskNode


class Exited(NamedTuple):
	code: int


class Signaled(NamedTuple):
	signum: int


Outcome: TypeAlias = Exited | Signaled

Step: TypeAlias = Task | Pipe

SUCCESS: Final = Exited(0)

if sys.platform == "win32":  # pragma: no cover
	RELAYED: Final[tuple[int, ...]] = (signal.SIGINT, signal.SIGBREAK)
	FORWARDED: Final[frozenset[int]] = frozenset()
	FORWARDED_OFF_TTY: Final[frozenset[int]] = frozenset()
else:
	RELAYED: Final[tuple[int, ...]] = (signal.SIGINT, signal.SIGQUIT, signal.SIGTERM, signal.SIGHUP)
	FORWARDED: Final[frozenset[int]] = frozenset({signal.SIGTERM, signal.SIGHUP})
	FORWARDED_OFF_TTY: Final[frozenset[int]] = frozenset({signal.SIGINT, signal.SIGQUIT})

FORWARDABLE: Final = FORWARDED | FORWARDED_OFF_TTY


def scoped_tasks(command: Command) -> TaskNode:
	"""
	>>> from pathlib import Path
	>>> from camas.v0.command import Command
	>>> leaf = scoped_tasks(Command(Task("run", env={"A": "1"}), env={"B": "2"}, cwd="fw"))
	>>> leaf.env, leaf.cwd == Path("fw")  # type: ignore[union-attr]
	({'B': '2', 'A': '1'}, True)
	"""
	return _scoped(command, {})


def _scoped(command: Command, seen: dict[int, TaskNode]) -> TaskNode:
	return expand_matrix(_root(command, seen), command.env, command.cwd)


def command_root(command: Command) -> TaskNode:
	"""
	>>> from camas.v0.command import Command
	>>> command_root(Command("pytest"))
	Task(cmd='pytest', name=None, env={}, cwd=None)
	>>> command_root(Command("build", "flash", name="ship")) == Sequential("build", "flash", name="ship")
	True
	>>> command_root(Command(Command("pytest", env={"K": "v"})))
	Task(cmd='pytest', name=None, env={'K': 'v'}, cwd=None)
	>>> command_root(Command("probe-rs run", name="flash")).name
	'flash'
	>>> shared = Command("probe")
	>>> command_root(Command(shared, shared)) == Sequential("probe", "probe")
	True
	"""
	return _root(command, {})


def _root(command: Command, seen: dict[int, TaskNode]) -> TaskNode:
	if id(command) not in seen:
		seen[id(command)] = lowered(command, partial(_scoped, seen=seen))
	return seen[id(command)]


def command_shape(command: Command) -> TaskNode:
	"""A Command's tasks as one node, with each `env=` and `cwd=` on the node it was written for.

	>>> from camas.v0.command import Command
	>>> command_shape(Command(Command("probe-rs run", cwd="fw"))) == command_shape(Command("probe-rs run", cwd="fw"))
	True
	>>> command_shape(Command(Command("a", "b", name="build", env={"K": "v"}), "c")) == Sequential(
	...     Sequential("a", "b", name="build", env={"K": "v"}), "c"
	... )
	True
	"""
	return _shape(command, {})


def _shape(command: Command, seen: dict[int, TaskNode]) -> TaskNode:
	if id(command) not in seen:
		seen[id(command)] = placed(lowered(command, partial(_shape, seen=seen)), command)
	return seen[id(command)]


def placed(node: TaskNode, command: Command) -> TaskNode:
	"""
	>>> from camas.v0.command import Command
	>>> own = Task("a", env={"K": "own"}, cwd="b")
	>>> placed(own, Command("a", env={"K": "v", "L": "w"}, cwd="c")) == Task(
	...     "a", env={"K": "own", "L": "w"}, cwd="b"
	... )
	True
	"""
	env: Final = {**command.env, **node.env}
	cwd: Final = node.cwd if node.cwd is not None else command.cwd
	match node:
		case Task():
			return dataclasses.replace(node, env=env, cwd=cwd)
		case Sequential() | Parallel() | Pipe():
			return rebuilt(node, *node.tasks, env=env, cwd=cwd)
		case _:
			assert_never(node)


def lowered(command: Command, inner: Callable[[Command], TaskNode]) -> TaskNode:
	match tuple(inner(task) if isinstance(task, Command) else task for task in command.tasks):
		case (task,):
			return named(task, command.name)
		case tasks:
			return Sequential(*tasks, name=command.name)


def named(node: TaskNode, name: str | None) -> TaskNode:
	"""
	>>> named(Task("a", name="kept"), "flash").name, named(Sequential("a"), "flash").name
	('kept', 'flash')
	"""
	match node:
		case _ if name is None or node.name is not None:
			return node
		case Task():
			return dataclasses.replace(node, name=name)
		case Sequential() | Parallel() | Pipe():
			return rebuilt(node, *node.tasks, name=name)
		case _:
			assert_never(node)


def attached_steps(node: TaskNode) -> tuple[Step, ...]:
	"""
	>>> [type(s).__name__ for s in attached_steps(Sequential("a", Sequential(Pipe("b", "c"))))]
	['Task', 'Pipe']
	>>> attached_steps(Parallel("a"))
	Traceback (most recent call last):
	    ...
	ValueError: a Command cannot hold a Parallel: its children would share one terminal

	Raises:
		ValueError: on a `Parallel`.
	"""
	match node:
		case Task() | Pipe():
			return (node,)
		case Sequential(tasks=children):
			return tuple(step for child in children for step in attached_steps(child))
		case Parallel():
			raise ValueError(task_problem(node))
		case _:
			assert_never(node)


def run_attached(node: TaskNode, base: Path | None) -> Outcome:
	"""
	>>> run_attached(Sequential(Task(("python", "-c", "pass")), Task(("python", "-c", "raise SystemExit(3)"))), None)
	Exited(code=3)
	"""
	return next(
		(
			outcome
			for outcome in (run_step(step, base) for step in attached_steps(node))
			if outcome != SUCCESS
		),
		SUCCESS,
	)


class Received(NamedTuple):
	signum: int
	replay_from: int


@dataclasses.dataclass
class Stages:
	procs: list[subprocess.Popen[bytes]] = dataclasses.field(
		default_factory=list[subprocess.Popen[bytes]]
	)
	received: list[Received] = dataclasses.field(default_factory=list[Received])
	spawns_begun: int = 0


def run_step(step: Step, base: Path | None) -> Outcome:
	stages: Final = Stages()
	with relaying(stages), reaping(stages.procs):
		try:
			spawn_stages(stages, stages_of(step), base)
		except UnstartableCommandError as exc:
			print(f"error: {exc}", file=sys.stderr)
			return Exited(NOT_FOUND_RC)
		returncode: Final = pipefail(tuple(proc.wait() for proc in stages.procs))
	return outcome_of(returncode, tuple(signum for signum, _ in stages.received))


def stages_of(step: Step) -> tuple[Task, ...]:
	"""
	>>> stages_of(Task("a"))
	(Task(cmd='a', name=None, env={}, cwd=None),)
	>>> from camas.v0.ref import Ref
	>>> stages_of(Pipe("a", Ref("b")))
	Traceback (most recent call last):
	    ...
	ValueError: Pipe stages must be Tasks — a nested group would mean several commands sharing one stream

	Raises:
		ValueError: on a pipe stage that is not a `Task`.
	"""
	match step:
		case Task():
			return (step,)
		case Pipe(tasks=stages):
			if not all(isinstance(stage, Task) for stage in stages):
				raise ValueError(STAGE_MESSAGE)
			return tuple(stage for stage in stages if isinstance(stage, Task))
		case _:
			assert_never(step)


def pipefail(returncodes: Sequence[int]) -> int:
	"""
	>>> pipefail((0, 0)), pipefail((1, 0)), pipefail((1, 2)), pipefail((-13, 0))
	(0, 1, 2, -13)
	"""
	return next((rc for rc in reversed(returncodes) if rc != 0), 0)


def outcome_of(returncode: int, received: Sequence[int]) -> Outcome:
	"""
	>>> outcome_of(3, ()), outcome_of(-2, (2,)), outcome_of(-11, (2,))
	(Exited(code=3), Signaled(signum=2), Exited(code=139))
	"""
	if returncode > 0:
		return Exited(returncode)
	if returncode == 0:
		return next((Signaled(signum) for signum in received if signum in FORWARDED), SUCCESS)
	if -returncode in received:
		return Signaled(-returncode)
	return Exited(128 - returncode)


def spawn_stages(stages: Stages, tasks: tuple[Task, ...], base: Path | None) -> None:
	upstream: int | None = None
	for index, task in enumerate(tasks):
		read_end, write_end = os.pipe() if index < len(tasks) - 1 else (None, None)
		try:
			stages.spawns_begun = index + 1
			proc = spawn(task, base, stdin=upstream, stdout=write_end)
		except BaseException:
			close_fd(read_end)
			raise
		finally:
			close_fd(write_end)
			close_fd(upstream)
		stages.procs.append(proc)
		for signum, replay_from in tuple(stages.received):
			if signum in FORWARDABLE and replay_from <= index:
				send(proc, signum)
		upstream = read_end


def spawn(
	task: Task, base: Path | None, *, stdin: int | None, stdout: int | None
) -> subprocess.Popen[bytes]:
	argv: Final = command_argv(task.cmd)
	cwd: Final = spawn_cwd(base, task.cwd)
	env: Final = inherited_env(task.env)
	try:
		return subprocess.Popen(
			spawn_argv(argv, env),
			stdin=stdin,
			stdout=stdout,
			env=env,
			cwd=cwd,
		)
	except (OSError, ValueError) as exc:
		raise UnstartableCommandError(start_error_message(exc, argv, cwd)) from exc


def close_fd(fd: int | None) -> None:
	if fd is not None:
		os.close(fd)


def send(proc: subprocess.Popen[bytes], signum: int) -> None:
	with suppress(OSError):
		proc.send_signal(signum)


@contextmanager
def reaping(procs: Sequence[subprocess.Popen[bytes]]) -> Generator[None]:
	try:
		yield
	finally:
		for proc in procs:
			if proc.poll() is None:
				proc.kill()
			proc.wait()


@contextmanager
def relaying(stages: Stages) -> Generator[None]:
	def relay(signum: int, _frame: FrameType | None) -> None:
		left_to_terminal: Final = signum in FORWARDED_OFF_TTY and in_foreground()
		stages.received.append(
			Received(signum, stages.spawns_begun if left_to_terminal else len(stages.procs))
		)
		if signum in FORWARDABLE and not left_to_terminal:
			for proc in stages.procs:
				send(proc, signum)

	previous: Final = {signum: signal.signal(signum, relay) for signum in RELAYED}
	try:
		yield
	finally:
		for signum, handler in previous.items():
			signal.signal(signum, handler if handler is not None else signal.SIG_DFL)


if sys.platform == "win32":  # pragma: no cover

	def in_foreground() -> bool:
		return False

else:

	def in_foreground() -> bool:
		try:
			terminal = os.open(os.ctermid(), os.O_RDONLY | os.O_NOCTTY)
		except OSError:
			return False
		try:
			return os.tcgetpgrp(terminal) == os.getpgrp()
		except OSError:
			return False
		finally:
			os.close(terminal)


def die_of(signum: int) -> NoReturn:  # pragma: no cover  # the process ends before coverage writes
	signal.signal(signum, signal.SIG_DFL)
	os.kill(os.getpid(), signum)
	sys.exit(128 + signum)
