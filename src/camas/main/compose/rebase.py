# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from os.path import normpath
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Final, cast

if sys.version_info >= (3, 11):
	from typing import assert_never
else:  # pragma: no cover
	from typing_extensions import assert_never

from ...core.folder_scope import seen_from
from ...core.scope import takes_paths
from ...v0.command import Command, retasked
from ...v0.task import Group, Task, rebuilt

if TYPE_CHECKING:
	from ...v0.command import CommandTask
	from ...v0.task import PathScope, TaskNode, WhenPredicate


def qualify(name: str | None, namespace: str) -> str | None:
	"""
	>>> qualify("build", "libs")
	'libs.build'
	>>> qualify("search.lint", "libs")
	'libs.search.lint'
	>>> qualify("build", "")
	'build'
	>>> qualify(None, "libs") is None
	True
	>>> qualify("", "libs")
	''
	"""
	if not namespace or not name:
		return name
	return f"{namespace}.{name}"


def rebase_cwd(cwd: Path | None, rel: PurePosixPath, *, is_root: bool) -> Path | None:
	"""
	>>> rebase_cwd(None, PurePosixPath("services/api"), is_root=True) == Path("services/api")
	True
	>>> rebase_cwd(None, PurePosixPath("services/api"), is_root=False) is None
	True
	>>> rebase_cwd(Path("rust"), PurePosixPath("services/api"), is_root=True) == Path(
	...     "services/api/rust"
	... )
	True
	>>> cwd = Path.cwd()
	>>> rebase_cwd(cwd, PurePosixPath("services/api"), is_root=True) == cwd
	True
	"""
	if cwd is None:
		return Path(rel) if is_root else None
	if cwd.is_absolute():
		return cwd
	return Path(rel / cwd.as_posix())


def rebase_str_prefix(value: str, rel: PurePosixPath) -> str:
	"""
	>>> rebase_str_prefix(".", PurePosixPath("services/api"))
	'services/api'
	>>> rebase_str_prefix("src", PurePosixPath("services/api"))
	'services/api/src'
	"""
	return Path(rel, value).as_posix()


def _inside(changed: tuple[str, ...], rel: PurePosixPath) -> dict[str, str]:
	"""
	>>> _inside(("services/api/src/a.py", "services/apix/b", "services/api"), PurePosixPath("services/api"))
	{'src/a.py': 'services/api/src/a.py', '.': 'services/api'}
	>>> _inside(("a.py",), PurePosixPath("."))
	{'a.py': 'a.py'}
	"""
	base: Final = rel.as_posix()
	return (
		{path: path for path in changed}
		if base == "."
		else {
			"." if path == base else path.removeprefix(f"{base}/"): path
			for path in changed
			if path == base or path.startswith(f"{base}/")
		}
	)


def rebase_part(part: str, rel: PurePosixPath, cwd: Path | None) -> str:
	if cwd is not None and not Path(part).parts:
		return part
	above: Final = {*Path(normpath(cwd or ".")).parts} == {".."}
	if above or cwd is None or cwd.is_absolute() or "{" in f"{cwd}{part}":
		return rebase_str_prefix(part, rel)
	return rebase_str_prefix(seen_from(cwd, part), rel)


def rebase_paths(
	paths: str | PathScope | None, rel: PurePosixPath, cwd: Path | None = None
) -> str | PathScope | None:
	"""
	>>> rebase_paths(None, PurePosixPath("api")) is None
	True
	>>> rebase_paths(".", PurePosixPath("api"))
	'api'
	>>> rebase_paths("src", PurePosixPath("api"))
	'api/src'
	>>> rebase_paths(lambda c: ("x",) if not c else c, PurePosixPath("api"))(())
	('api/x',)
	"""
	match paths:
		case None:
			return None
		case str():
			return rebase_part(paths, rel, cwd)
		case _:
			return RebasedPaths(paths, rel, cwd)  # zuban: ignore[return-value] # misses __call__


@dataclass(frozen=True)
class RebasedPaths:
	"""
	>>> scoped = RebasedPaths(lambda c: c or (".",), PurePosixPath("api"))
	>>> scoped(())
	('api',)
	>>> scoped(("api/src/a.py", "other/b.py"))
	('api/src/a.py',)
	>>> scoped(("other/b.py",))
	()
	>>> RebasedPaths(lambda c: ("./x/", "../y", "/z", *c), PurePosixPath("api"))(("api/a",))
	('api/x', 'api/../y', '/z', 'api/a')
	>>> options = RebasedPaths(lambda c: ("--only", *c), PurePosixPath("api"))
	>>> options(("api/app/c.py", "api/-a.py")), options(())
	(('--only', 'api/app/c.py', 'api/-a.py'), ('--only',))
	"""

	inner: PathScope = field(hash=False)
	rel: PurePosixPath
	cwd: Path | None = None

	def __call__(self, changed: tuple[str, ...]) -> tuple[str, ...]:
		inside = _inside(changed, self.rel)
		return (
			tuple(
				inside.get(part)
				or (part if part.startswith("-") else rebase_part(part, self.rel, self.cwd))
				for part in self.inner(tuple(inside))
			)
			if inside or not changed
			else ()
		)


def rebase_when(
	when: str | tuple[str, ...] | WhenPredicate | None, rel: PurePosixPath
) -> str | tuple[str, ...] | WhenPredicate | None:
	"""
	>>> rebase_when(None, PurePosixPath("api")) is None
	True
	>>> rebase_when("src", PurePosixPath("api"))
	'api/src'
	>>> rebase_when(("src", "include"), PurePosixPath("api"))
	('api/src', 'api/include')
	>>> rebase_when(lambda c: bool(c), PurePosixPath("api"))(("api/x",))
	True
	"""
	match when:
		case None:
			return None
		case str():
			return rebase_str_prefix(when, rel)
		case tuple():
			return tuple(
				rebase_str_prefix(w, rel)  # ty: ignore[invalid-argument-type]
				for w in when
			)
		case _:
			return RebasedWhen(when, rel)  # zuban: ignore[return-value] # misses __call__


@dataclass(frozen=True)
class RebasedWhen:
	"""
	>>> wrapped = RebasedWhen(lambda c: "x" in c, PurePosixPath("api"))
	>>> wrapped(("api/x", "other/y"))
	True
	>>> wrapped(("other/y",))
	False
	"""

	inner: WhenPredicate = field(hash=False)
	rel: PurePosixPath

	def __call__(self, changed: tuple[str, ...]) -> bool:
		inside = tuple(_inside(changed, self.rel))
		return bool(inside) and self.inner(inside)


def rebase_tree(
	node: TaskNode,
	rel: PurePosixPath,
	namespace: str,
	*,
	is_root: bool,
	cwd_above: Path | None = None,
	paths_above: str | PathScope | None = None,
) -> TaskNode:
	"""
	>>> rebase_tree(
	...     Task("ruff {paths}", paths="."), PurePosixPath("services/api"), "api", is_root=True
	... ) == Task("ruff {paths}", cwd=Path("services/api"), paths="services/api")
	True
	>>> rebase_tree(
	...     Task("cargo build", cwd="rust"), PurePosixPath("services/api"), "api", is_root=False
	... ) == Task("cargo build", cwd=Path("services/api/rust"))
	True
	>>> from camas.v0.task import Sequential
	>>> rebase_tree(
	...     Sequential(Task("cargo build", name="c"), name="ci"),
	...     PurePosixPath("services/api"),
	...     "api",
	...     is_root=True,
	... ) == Sequential(Task("cargo build", "api.c", cwd="services/api"), cwd="services/api", name="api.ci")
	True
	"""
	start: Final = node.cwd if node.cwd is not None else cwd_above
	scope: Final = node.paths if node.paths is not None else paths_above
	inherits: Final = start != cwd_above and (isinstance(node, Group) or takes_paths(node))
	paths: Final = rebase_paths(scope if inherits else node.paths, rel, start)
	match node:
		case Task(
			cmd=cmd,
			name=name,
			env=env,
			cwd=cwd,
			help=help,
			mutates=mutates,
			when=when,
			agent_format=agent_format,
		):
			return Task(
				cmd=cmd,
				name=qualify(name, namespace),
				env=env,
				cwd=rebase_cwd(cwd, rel, is_root=is_root and start is None),
				help=help,
				mutates=mutates,
				paths=paths,
				when=rebase_when(when, rel),
				agent_format=agent_format,
			)
		case Group() as group:
			return rebuilt(
				group,
				*(
					rebase_tree(
						child, rel, namespace, is_root=is_root, cwd_above=start, paths_above=scope
					)
					for child in group.tasks
				),
				name=qualify(group.name, namespace),
				cwd=rebase_cwd(group.cwd, rel, is_root=is_root and start is None),
				paths=paths,
				when=rebase_when(group.when, rel),
			)
		case _:
			assert_never(node)


def rebase_command(
	command: Command,
	rel: PurePosixPath,
	namespace: str,
	*,
	is_root: bool = True,
	cwd_above: Path | None = None,
	memo: dict[tuple[int, Path | None], Command] | None = None,
) -> Command:
	"""
	>>> from camas.v0.command import Command
	>>> rebased = rebase_command(
	...     Command(Task("cargo run", cwd="fw"), name="run"), PurePosixPath("apps/x"), "x"
	... )
	>>> rebased.name, rebased.cwd == Path("apps/x"), rebased.tasks[0].cwd == Path("apps/x/fw")
	('x.run', True, True)
	>>> outer = Command(Command("probe-rs run", name="flash", cwd="fw"), name="ship")
	>>> inner = rebase_command(outer, PurePosixPath("apps/x"), "x").tasks[0]
	>>> inner.name, inner.cwd == Path("apps/x/fw")  # type: ignore[union-attr]
	('x.flash', True)
	>>> shared = Command("probe-rs run")
	>>> twice = rebase_command(Command(shared, shared), PurePosixPath("apps/x"), "x")
	>>> twice.tasks[0] is twice.tasks[1]
	True
	"""
	start: Final = command.cwd if command.cwd is not None else cwd_above
	seen: Final[dict[tuple[int, Path | None], Command]] = {} if memo is None else memo
	key: Final = (id(command), cwd_above)
	if not is_root and key in seen:
		return seen[key]
	rebased: Final = retasked(
		command,
		tuple(
			rebase_command(task, rel, namespace, is_root=False, cwd_above=start, memo=seen)
			if isinstance(task, Command)
			else cast(
				"CommandTask",
				rebase_tree(task, rel, namespace, is_root=False, cwd_above=start),
			)
			for task in command.tasks
		),
		name=qualify(command.name, namespace),
		cwd=rebase_cwd(command.cwd, rel, is_root=is_root),
	)
	return rebased if is_root else seen.setdefault(key, rebased)
