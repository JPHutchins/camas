# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

"""Filling a Command's params and substituting their values into its tasks."""

from __future__ import annotations

import dataclasses
import re
import shlex
import sys
from enum import Enum, auto
from pathlib import Path
from typing import TYPE_CHECKING, Final

if sys.version_info >= (3, 11):
	from typing import assert_never
else:  # pragma: no cover
	from typing_extensions import assert_never

from ..v0.command import ACCEPTED_VALUES, Required
from ..v0.task import Parallel, Pipe, Sequential, Task, rebuilt
from .task import did_you_mean

if TYPE_CHECKING:
	from collections.abc import Mapping, Sequence

	from ..v0.command import AnyParam, ParamValue
	from ..v0.task import TaskNode


PARAM_TOKEN: Final = re.compile(r"\{(\w+)\}")


class Text(Enum):
	"""A leaf's text a param fills."""

	ARGV = auto()
	ENV = auto()
	CWD = auto()


EVERY_TEXT: Final = frozenset(Text)


class Surface(Enum):
	"""Where a param's value comes from."""

	CLI = auto()
	MCP = auto()


def filled(
	command: str,
	params: Mapping[str, AnyParam],
	positional: Sequence[str],
	keyword: Mapping[str, ParamValue],
	surface: Surface,
	*,
	positional_names: Sequence[str] | None = None,
) -> dict[str, ParamValue]:
	"""
	>>> from camas.v0.command import Param
	>>> params = {"version": Param(str), "count": Param(int, 1)}
	>>> filled("release", params, ("0.1.31",), {}, Surface.CLI)
	{'version': '0.1.31', 'count': 1}
	>>> filled("release", params, (), {"version": "a,b", "count": "5"}, Surface.MCP)
	{'version': 'a,b', 'count': 5}
	>>> filled("release", params, (), {}, Surface.CLI)
	Traceback (most recent call last):
	    ...
	ValueError: release requires --version VALUE
	>>> filled("release", params, (), {}, Surface.MCP)
	Traceback (most recent call last):
	    ...
	ValueError: release requires param 'version'
	>>> filled("release", params, ("1",), {"version": "2"}, Surface.CLI)
	Traceback (most recent call last):
	    ...
	ValueError: release got --version both by position and by name
	>>> filled("release", params, ("1", "2", "3"), {}, Surface.CLI)
	Traceback (most recent call last):
	    ...
	ValueError: release takes at most 2 positional values, got 3: 1 2 3
	>>> filled("release", params, (), {"verison": "1"}, Surface.MCP)
	Traceback (most recent call last):
	    ...
	ValueError: release has no param 'verison'; did you mean 'version'? (known: version, count)
	>>> filled("ship", params, ("1",), {}, Surface.CLI, positional_names=())
	Traceback (most recent call last):
	    ...
	ValueError: ship takes at most 0 positional values, got 1: 1
	>>> filled("ship", params, ("1",), {}, Surface.CLI, positional_names=("count",))
	Traceback (most recent call last):
	    ...
	ValueError: ship requires --version VALUE

	Raises:
		ValueError: on an unknown name, too many positional values, a param given both ways,
			a missing required param, or a value its type does not parse.
	"""
	unknown: Final = next((name for name in keyword if name not in params), None)
	if unknown is not None:
		known = ", ".join(params) or "none"
		raise ValueError(
			f"{command} has no param {unknown!r}{did_you_mean(unknown, params)} (known: {known})"
		)
	ordered: Final = tuple(params) if positional_names is None else tuple(positional_names)
	if len(positional) > len(ordered):
		raise ValueError(
			f"{command} takes at most {len(ordered)} positional "
			f"value{'' if len(ordered) == 1 else 's'}, got {len(positional)}: "
			f"{shlex.join(positional)}"
		)
	by_position: Final = dict(zip(ordered, positional, strict=False))
	twice: Final = next((name for name in by_position if name in keyword), None)
	if twice is not None:
		raise ValueError(f"{command} got {spelled(twice, surface)} both by position and by name")
	given: Final[Mapping[str, ParamValue]] = {**by_position, **keyword}
	return {name: value_of(command, name, param, given, surface) for name, param in params.items()}


def value_of(
	command: str,
	name: str,
	param: AnyParam,
	given: Mapping[str, ParamValue],
	surface: Surface,
) -> ParamValue:
	if name in given:
		return parsed(name, param, given[name], surface)
	match param.default:
		case Required():
			raise ValueError(f"{command} requires {required_hint(name, surface)}")
		case default:
			return default


def parsed(name: str, param: AnyParam, raw: ParamValue, surface: Surface) -> ParamValue:
	"""
	>>> from camas.v0.command import Param
	>>> parsed("count", Param(int), "5", Surface.CLI), parsed("ratio", Param(float), 2, Surface.MCP)
	(5, 2.0)
	>>> parsed("count", Param(int), "abc", Surface.CLI)
	Traceback (most recent call last):
	    ...
	ValueError: --count expects an int, got 'abc'
	>>> parsed("chip", Param(str), 5, Surface.MCP)
	Traceback (most recent call last):
	    ...
	ValueError: param 'chip' expects a str, got 5
	>>> parsed("count", Param(int), True, Surface.MCP)
	Traceback (most recent call last):
	    ...
	ValueError: param 'count' expects an int, got True

	Raises:
		ValueError: when `raw` is a bool, a number for a type that does not accept it, or a
			string its type does not parse.
	"""
	problem: Final = (
		f"{spelled(name, surface)} expects {'an' if param.type is int else 'a'} "
		f"{param.type.__name__}, got {raw!r}"
	)
	if isinstance(raw, str):
		try:
			return param.type(raw)
		except ValueError:
			raise ValueError(problem) from None
	if type(raw) not in ACCEPTED_VALUES[param.type]:
		raise ValueError(problem)
	return param.type(raw)


def spelled(name: str, surface: Surface) -> str:
	"""
	>>> spelled("dry_chip", Surface.CLI), spelled("dry_chip", Surface.MCP)
	('--dry-chip', "param 'dry_chip'")
	"""
	match surface:
		case Surface.CLI:
			return f"--{name.replace('_', '-')}"
		case Surface.MCP:
			return f"param {name!r}"
		case _:
			assert_never(surface)


def required_hint(name: str, surface: Surface) -> str:
	match surface:
		case Surface.CLI:
			return f"{spelled(name, surface)} VALUE"
		case Surface.MCP:
			return spelled(name, surface)
		case _:
			assert_never(surface)


def substituted(
	node: TaskNode, values: Mapping[str, ParamValue], texts: frozenset[Text] = EVERY_TEXT
) -> TaskNode:
	"""
	>>> substituted(Task("flash --chip {chip}"), {"chip": "a b"})
	Task(cmd=('flash', '--chip', 'a b'), name=None, env={}, cwd=None)
	>>> substituted(Task(("run", "{n}{n}"), env={"N": "{n}"}, cwd="b/{n}"), {"n": 2}).env
	{'N': '2'}
	>>> substituted(Sequential("a {x}", "b"), {"x": "{y}", "y": "z"}).tasks[0].cmd  # type: ignore[union-attr]
	('a', '{y}')
	>>> substituted(Pipe("gen {UNDECLARED}", "cat"), {"x": "1"}) == Pipe("gen {UNDECLARED}", "cat")
	True
	>>> substituted(Task("sh -c 'echo ${x} {x}'"), {"x": 1}).cmd  # type: ignore[union-attr]
	('sh', '-c', 'echo $1 1')
	>>> substituted(Task("echo '$'{x}"), {"x": "V"}).cmd  # type: ignore[union-attr]
	('echo', '$V')
	>>> (node := Task("echo {x}")) is substituted(node, {})
	True
	>>> only_cwd = substituted(Task("a {x}", env={"X": "{x}"}, cwd="b/{x}"), {"x": 1}, frozenset({Text.CWD}))
	>>> only_cwd.cmd, only_cwd.env, only_cwd.cwd.as_posix()  # type: ignore[union-attr]
	('a {x}', {'X': '{x}'}, 'b/1')
	"""
	if not values:
		return node
	return _substituted(node, {name: str(value) for name, value in values.items()}, texts)


def _substituted(node: TaskNode, by_name: Mapping[str, str], texts: frozenset[Text]) -> TaskNode:
	match node:
		case Task(cmd=cmd, env=env, cwd=cwd):
			return dataclasses.replace(
				node,
				cmd=substituted_cmd(cmd, by_name) if Text.ARGV in texts else cmd,
				env=substituted_env(env, by_name) if Text.ENV in texts else env,
				cwd=substituted_cwd(cwd, by_name) if Text.CWD in texts else cwd,
			)
		case Sequential() | Parallel() | Pipe():
			return rebuilt(node, *(_substituted(child, by_name, texts) for child in node.tasks))
		case _:
			assert_never(node)


def substituted_env(env: Mapping[str, str], texts: Mapping[str, str]) -> dict[str, str]:
	"""
	>>> substituted_env({"K": "{x}-{y}"}, {"x": "1"})
	{'K': '1-{y}'}
	"""
	return {key: substituted_text(value, texts) for key, value in env.items()}


def substituted_cwd(cwd: Path | None, texts: Mapping[str, str]) -> Path | None:
	"""
	>>> substituted_cwd(Path("b/{x}"), {"x": "1"}).as_posix(), substituted_cwd(None, {"x": "1"})  # type: ignore[union-attr]
	('b/1', None)
	"""
	return Path(substituted_text(str(cwd), texts)) if cwd is not None else None


def substituted_cmd(cmd: str | tuple[str, ...], texts: Mapping[str, str]) -> str | tuple[str, ...]:
	"""
	>>> substituted_cmd("echo {x}", {"y": "1"})
	'echo {x}'
	>>> substituted_cmd("echo {x} 'a b'", {"x": "it's"})
	('echo', "it's", 'a b')
	"""
	match cmd:
		case str():
			if not any(f"{{{name}}}" in cmd for name in texts):
				return cmd
			return tuple(substituted_text(token, texts) for token in shlex.split(cmd))
		case tuple():
			return tuple(substituted_text(token, texts) for token in cmd)
		case _:
			assert_never(cmd)


def substituted_text(text: str, texts: Mapping[str, str]) -> str:
	return PARAM_TOKEN.sub(lambda match: texts.get(match[1], match[0]), text)
