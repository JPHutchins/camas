# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

"""Fixers whose scope is too wide, or clashes with a task that runs at the same time."""

from __future__ import annotations

import posixpath
import sys
from itertools import chain, combinations, product
from typing import TYPE_CHECKING, Final, NamedTuple

if sys.version_info >= (3, 11):
	from typing import assert_never
else:  # pragma: no cover
	from typing_extensions import assert_never

from ..v0.task import Group, Sequential, Task
from .changed import Folder, files_in, files_within, folders_narrowed_to, names_of, real, within
from .folder_scope import project_cwd, project_path, seen_from
from .matrix import node_bindings, substitute_cwd, substitute_in_str
from .scope import takes_paths
from .task import task_label

if TYPE_CHECKING:
	from collections.abc import Iterable
	from pathlib import Path

	from ..v0.task import PathScope, TaskNode
	from .task import MatrixBinding


def mutation_warnings(nodes: Iterable[TaskNode], root: Path | None) -> tuple[str, ...]:
	found: Final = combined(scopes_of(node, None, None) for node in nodes)
	any_file: Final = (
		any_file_message(task)
		for task in found.tasks
		if task.mutates and any(map(takes_any_file, (task, located(task, root))))
	)
	return (*dict.fromkeys(any_file), *overlap_messages(found.concurrent, root))


def any_file_message(fixer: ScopedTask) -> str:
	return (
		f"task {fixer.label!r} rewrites files (mutates=True) and covers everything in its folder, "
		'as paths="." does, so a scoped run can hand it files of any type; name its types with '
		'paths=by_suffix((".py",)), or declare that it takes any file with '
		'paths=by_glob(("**/*",))'
	)


def overlap_messages(
	concurrent: tuple[tuple[ScopedTask, ScopedTask], ...], root: Path | None
) -> tuple[str, ...]:
	if not concurrent or root is None:
		return ()
	project: Final = Folder(".", files_in(root, "."), real(root))
	files: Final = {
		key: files_of(located(scoped, root), project)
		for key, scoped in {
			scoped.scope_key: scoped for scoped in chain.from_iterable(concurrent)
		}.items()
	}
	shared: Final = {
		(a, b): min(both)
		for a, b in {(a.scope_key, b.scope_key) for a, b in concurrent}
		if (both := files[a] & files[b])
	}
	shared_by_labels: Final = {
		(fixer.label, other.label): file
		for fixer, other in concurrent
		if (file := shared.get((fixer.scope_key, other.scope_key))) is not None
	}
	return tuple(
		f"tasks {fixer!r} and {other!r} can run at the same time and both cover {file!r}, which "
		f"{fixer!r} can rewrite; put them in a Sequential, or give them paths= that don't overlap"
		for (fixer, other), file in shared_by_labels.items()
	)


class ScopedTask(NamedTuple):
	label: str
	mutates: bool
	paths: str | PathScope
	cwd: Path | None

	@property
	def scope_key(self) -> tuple[str | int, Path | None]:
		return (self.paths if isinstance(self.paths, str) else id(self.paths), self.cwd)

	def bound(self, binding: MatrixBinding) -> ScopedTask:
		return self._replace(
			paths=substitute_in_str(self.paths, binding)
			if isinstance(self.paths, str)
			else self.paths,
			cwd=substitute_cwd(self.cwd, binding),
		)


def located(scoped: ScopedTask, root: Path | None) -> ScopedTask:
	return scoped if root is None else scoped._replace(cwd=project_cwd(scoped.cwd, real(root)))


def takes_any_file(scoped: ScopedTask) -> bool:
	"""
	>>> from pathlib import Path
	>>> [takes_any_file(ScopedTask("t", True, p, Path("web"))) for p in ("./", "web/", "web/src", "we")]
	[True, True, False, False]
	"""
	return isinstance(scoped.paths, str) and within(
		"." if scoped.cwd is None else posixpath.normpath(scoped.cwd.as_posix()), scoped.paths
	)


def files_of(scoped: ScopedTask, project: Folder) -> frozenset[str]:
	"""Empty for a scope that can't be known.

	>>> from pathlib import Path
	>>> project = Folder(".", ("a.py", "web/b.py", "web/c.ts"))
	>>> def files(paths: str | PathScope, cwd: Path | None = None) -> list[str]:
	...     return sorted(files_of(ScopedTask("t", False, paths, cwd), project))
	>>> files("web"), files(lambda c: c[:1], Path("web")), files(lambda c: ("--all", *c))
	(['web/b.py', 'web/c.ts'], ['web/b.py'], [])
	"""
	if scoped.cwd is not None and scoped.cwd.is_absolute():
		return frozenset()
	names: Final = names_of(folders_narrowed_to(scoped.cwd, (project,)))
	if isinstance(scoped.paths, str):
		covered: Final = project_path(seen_from(scoped.cwd, scoped.paths), project.root)
		return frozenset(files_within(names, covered))
	try:
		parts: Final = frozenset(scoped.paths(names) if names else ())
	except Exception:
		return frozenset()
	return parts if parts.issubset(names) else frozenset()


class Scopes(NamedTuple):
	tasks: tuple[ScopedTask, ...]
	concurrent: tuple[tuple[ScopedTask, ScopedTask], ...]


def scopes_of(
	node: TaskNode, ancestor_cwd: Path | None, ancestor_paths: str | PathScope | None
) -> Scopes:
	cwd: Final = node.cwd if node.cwd is not None else ancestor_cwd
	paths: Final = node.paths if node.paths is not None else ancestor_paths
	match node:
		case Task():
			return Scopes(
				(ScopedTask(task_label(node), node.mutates, "." if paths is None else paths, cwd),)
				if takes_paths(node)
				else (),
				(),
			)
		case Group():
			children: Final = tuple(scopes_of(child, cwd, paths) for child in node.tasks)
			beside: Final = () if isinstance(node, Sequential) else with_a_fixer(children)
			return in_every_cell(
				combined((*children, Scopes((), tuple(beside)))),
				node_bindings(
					{
						axis: values or (f"{{{axis}}}",)
						for axis, values in (node.matrix or {}).items()
					},
					node.variants,
				),
			)
		case _:
			assert_never(node)


def combined(scopes: Iterable[Scopes]) -> Scopes:
	each: Final = tuple(scopes)
	return Scopes(
		tuple(chain.from_iterable(one.tasks for one in each)),
		tuple(chain.from_iterable(one.concurrent for one in each)),
	)


def with_a_fixer(children: tuple[Scopes, ...]) -> Iterable[tuple[ScopedTask, ScopedTask]]:
	return (
		(a, b) if (not a.mutates, a.label) <= (not b.mutates, b.label) else (b, a)
		for one, another in combinations(children, 2)
		for a, b in product(one.tasks, another.tasks)
		if a.mutates or b.mutates
	)


def in_every_cell(scopes: Scopes, bindings: tuple[MatrixBinding, ...]) -> Scopes:
	return Scopes(
		tuple(task.bound(binding) for binding in bindings for task in scopes.tasks),
		tuple(
			(a.bound(binding), b.bound(binding))
			for binding in bindings
			for a, b in scopes.concurrent
		),
	)
