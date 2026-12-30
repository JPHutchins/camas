# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

"""What a scope reaches in a changed folder."""

from __future__ import annotations

import dataclasses
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Final

from .changed import (
	Deleted,
	File,
	Folder,
	ancestors,
	files_within,
	located,
	names_of,
	narrowed_to,
	path_of,
	root_of,
	touches,
	within,
)
from .project import exists

if TYPE_CHECKING:
	from collections.abc import Iterable

	from ..v0.task import PathScope, Task
	from .changed import ChangedPath


def as_in_a_full_run(
	paths: PathScope, changed: tuple[ChangedPath, ...], cwd: Path | None
) -> tuple[str, ...]:
	"""
	>>> src = Folder("src", ("src/a.py", "src/b/c.py", "src/d.rs"))
	>>> def python(*default: str) -> PathScope:
	...     return lambda c: tuple(p for p in c if p.endswith(".py")) if c else default
	>>> as_in_a_full_run(python("."), (src, "e.py"), None)
	('src', 'e.py')
	>>> as_in_a_full_run(python("src/b", "src/a.py"), (src,), None)
	('src/a.py', 'src/b')
	>>> as_in_a_full_run(python("src/b"), (src,), None)
	('src/a.py', 'src/b/c.py')
	"""
	parts: Final = kept(paths, changed, cwd)
	folders: Final = tuple(c for c in changed if isinstance(c, Folder))
	if not folders or not frozenset(parts).issubset(names_of(changed)):
		return parts
	targets: Final = full_run_targets(paths(()), cwd)
	covered: Final = {
		file: part
		for folder in folders
		for file, part in parts_of_the_full_run(folder, frozenset(parts), targets).items()
	}
	return outermost(
		(covered.get(part, part) for part in parts), frozenset(covered.values()), changed
	)


def files_in_scope(paths: str | PathScope, changed: tuple[ChangedPath, ...]) -> frozenset[str]:
	"""
	>>> web = Folder("web", ("web/a.ts", "web/b.md", "web/app/c.ts"))
	>>> sorted(files_in_scope("web/app", (web,)))
	['web/app/c.ts']
	>>> sorted(files_in_scope(lambda c: c[:2], (web, "z")))
	['web/a.ts', 'web/b.md']
	"""
	names: Final = names_of(changed)
	return frozenset(
		files_within(names, paths)
		if isinstance(paths, str)
		else frozenset(kept(paths, changed)).intersection(names)
	)


def in_the_project(task: Task, changed: tuple[ChangedPath, ...]) -> Task:
	"""
	>>> from camas.v0.task import Task
	>>> root = Path.cwd().resolve()
	>>> def cwd(at: Path, known: Path | None) -> Path | None:
	...     return in_the_project(Task("t", cwd=at), (Folder("src", (), known),)).cwd
	>>> cwd(root / "web", root) == Path("web"), cwd(root, root) == Path()
	(True, True)
	>>> cwd(root / "web", None) == root / "web", cwd(root.parent, root) == root.parent
	(True, True)
	"""
	root: Final = root_of(changed)
	cwd: Final = None if root is None else project_cwd(task.cwd, root)
	started: Final = (
		task
		if cwd is None or task.cwd is None or cwd == task.cwd
		else dataclasses.replace(
			task,
			cwd=cwd,
			when=cwd.as_posix() if task.when in (None, task.cwd.as_posix()) else task.when,
		)
	)
	if not isinstance(task.paths, str):
		return started
	covered: Final = seen_from(cwd, task.paths)
	places: Final = (covered, project_path(covered, root))
	return dataclasses.replace(
		started,
		paths=next((p for p in places if any(touches(c, p) for c in changed)), covered),
	)


def project_cwd(cwd: Path | None, root_without_links: Path) -> Path | None:
	"""The folder to compare changed paths with, for a command that starts in `cwd`.

	>>> root = Path.cwd().resolve()
	>>> project_cwd(Path("web/.."), root) == Path(), project_cwd(Path("../x"), root) == Path("../x")
	(True, True)
	>>> project_cwd(Path(".."), root) == project_cwd(Path("../.."), root) == Path()
	True
	"""
	start: Final = located(root_without_links / (cwd or "."))
	if cwd and not cwd.is_absolute() and root_without_links.is_relative_to(start):
		return Path()
	return None if cwd is None else Path(project_path(cwd.as_posix(), root_without_links))


def project_path(path: str, root_without_links: Path | None) -> str:
	if root_without_links is None:
		return path
	found: Final = located(root_without_links / path)
	return (
		found.relative_to(root_without_links).as_posix()
		if found.is_relative_to(root_without_links)
		else path
	)


def seen_from(cwd: Path | None, part: str) -> str:
	"""What a task's `paths=` covers, from the project's folder.

	>>> [seen_from(Path("web"), part) for part in (".", "web/app", "src")]
	['web', 'web/app', 'web/src']
	"""
	return part if cwd is None or within(part, cwd.as_posix()) else (cwd / part).as_posix()


def seen_from_above(
	cwd: Path | None, parts: tuple[str, ...], changed: tuple[ChangedPath, ...]
) -> tuple[str, ...]:
	root: Final = root_of(changed)
	if cwd is None or root is None or project_cwd(cwd, root) != Path():
		return parts
	folder: Final = root.relative_to(located(root / cwd))
	return tuple(
		(folder / p).as_posix() if Path(p).parts and exists(root / p) else p for p in parts
	)


def outermost(
	parts: Iterable[str], folders: frozenset[str], changed: tuple[ChangedPath, ...]
) -> tuple[str, ...]:
	"""
	>>> outermost(("web", "web/a", "web/ignored"), frozenset({"web"}), (Folder("web", ("web/a",)), "web/ignored"))
	('web', 'web/ignored')
	"""
	unlisted: Final = frozenset(
		path_of(c) for c in changed if isinstance(c, (str, File))
	).difference(*(c.files for c in changed if isinstance(c, Folder)))
	return tuple(
		part
		for part in dict.fromkeys(parts)
		if not folders
		or part in unlisted
		or not any(a in folders and a != part for a in ancestors(part))
	)


def kept(
	paths: PathScope, changed: tuple[ChangedPath, ...], cwd: Path | None = None
) -> tuple[str, ...]:
	"""
	>>> kept(lambda c: c or (".",), (Folder("empty", ()),))
	()
	>>> kept(lambda c: ("--only", *c), ("web/a", "b"), Path("web"))
	('--only', 'web/a')
	"""
	names: Final = names_of(changed)
	deleted: Final = frozenset(c.path for c in changed if isinstance(c, Deleted))
	inside: Final = names_of(narrowed_to(cwd, changed))
	outside: Final = frozenset(names).difference(inside)
	parts: Final = paths(names) if names or not changed else ()
	dropped: Final = deleted | outside
	return (
		tuple(part for part in parts if part not in dropped)
		if inside or outside.isdisjoint(parts)
		else ()
	)


def full_run_targets(parts: tuple[str, ...], cwd: Path | None) -> frozenset[str]:
	"""
	>>> sorted(full_run_targets((".", "src/"), None))
	['.', 'src']
	>>> sorted(full_run_targets((".", "src", "web/app"), Path("web")))
	['web', 'web/app', 'web/src']
	"""
	return frozenset(PurePosixPath(seen_from(cwd, part)).as_posix() for part in parts)


def parts_of_the_full_run(
	folder: Folder, wanted: frozenset[str], targets: frozenset[str]
) -> dict[str, str]:
	"""
	>>> src = Folder("src", ("src/a", "src/b/c"))
	>>> parts_of_the_full_run(src, frozenset(src.files), frozenset({"."}))
	{'src/a': 'src', 'src/b/c': 'src'}
	>>> parts_of_the_full_run(src, frozenset(src.files), frozenset({"src/b"}))
	{}
	"""
	files: Final = tuple(file for file in folder.files if file in wanted)
	if not targets.isdisjoint(ancestors(folder.path)):
		return dict.fromkeys(files, folder.path)
	covered: Final = {
		file: part
		for file in files
		for part in (next((a for a in ancestors(file) if a in targets), None),)
		if part is not None
	}
	return covered if len(covered) == len(files) else {}
