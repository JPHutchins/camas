# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import os
import sys
from itertools import chain
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Final, Literal, NamedTuple, TypeAlias

from .checkout import git_output
from .project import exists

if sys.version_info >= (3, 11):
	from typing import assert_never
else:  # pragma: no cover
	from typing_extensions import assert_never

if TYPE_CHECKING:
	from collections.abc import Iterable


class Folder(NamedTuple):
	path: str


class Deleted(NamedTuple):
	path: str


ChangedPath: TypeAlias = str | Folder | Deleted
"""A `str` is a file that exists."""


def to_changed(
	raw: Iterable[str],
	base: Path,
	*,
	start: Path | None = None,
	source: Literal["typed", "event"] = "typed",
) -> tuple[ChangedPath, ...] | None:
	"""`()` for the whole project, `None` when nothing in it changed.

	Raises:
		ValueError: for a typed path that neither exists nor is known to git as deleted.

	>>> import tempfile
	>>> d = Path(tempfile.mkdtemp()); (d / "src").mkdir()
	>>> _ = (d / "src" / "a.py").write_text(""); _ = (d / "b.py").write_text("")
	>>> to_changed([str(d / "src" / "a.py"), "b.py", tempfile.mkdtemp()], d)
	('src/a.py', 'b.py')
	>>> to_changed(["src"], d)
	(Folder(path='src'),)
	>>> to_changed([], d), to_changed(["b.py", "."], d), to_changed([".."], d)
	((), (), ())
	>>> to_changed(["", "  "], d), to_changed([tempfile.mkdtemp()], d)
	(None, None)
	>>> to_changed(["src", "."], d, source="event") is None
	True
	"""
	root: Final = base.resolve()
	entries: Final = tuple(raw)
	origin: Final = root if start is None else start.resolve()
	found: Final = tuple(
		(entry, path, changed_at(root, path, source))
		for entry in entries
		if entry.strip()
		for path in (located(origin / entry),)
	)
	unknown: Final = tuple(entry for entry, _, changed in found if changed is None)
	if unknown:
		raise ValueError(
			f"no such file or folder in {origin}: {', '.join(unknown)}; "
			"leave out a file that was deleted in an earlier commit"
		)
	if not entries or (
		source == "typed" and any(root.is_relative_to(path) for _, path, _ in found)
	):
		return ()
	return tuple(chain.from_iterable(changed or () for _, _, changed in found)) or None


def located(path: Path) -> Path:
	"""A link without a target is its own location."""
	resolved: Final = path.resolve()
	return resolved if exists(resolved) else path.parent.resolve() / path.name


def changed_at(
	root: Path, path: Path, source: Literal["typed", "event"]
) -> tuple[ChangedPath, ...] | None:
	"""`None` for a refused path."""
	if exists(path):
		if not path.is_relative_to(root) or (source == "event" and path.is_dir()):
			return ()
		inside: Final = path.relative_to(root).as_posix()
		return (Folder(inside) if path.is_dir() else inside,)
	gone: Final = (path,) if source == "event" or os.path.lexists(path) else deleted_files(path)
	return (
		tuple(
			Deleted(file.relative_to(root).as_posix()) for file in gone if file.is_relative_to(root)
		)
		if gone
		else None
	)


def deleted_files(missing: Path) -> tuple[Path, ...]:
	directory: Final = next((parent for parent in missing.parents if os.path.isdir(parent)), None)  # noqa: PTH112  # Path.is_dir raises for a name that is too long before 3.14
	if directory is None:
		return ()
	name: Final = missing.relative_to(directory).as_posix()
	return tuple(
		directory / known
		for known in dict.fromkeys(
			(
				*listed(directory, "ls-files", "-z", "--", name),
				*listed(directory, "ls-tree", "-r", "-z", "--name-only", "HEAD", "--", name),
			)
		)
	)


def listed(directory: Path, *args: str) -> tuple[str, ...]:
	return tuple(
		filter(None, (git_output(directory, "--literal-pathspecs", *args) or "").split("\0"))
	)


def path_of(changed: ChangedPath) -> str:
	match changed:
		case str():
			return changed
		case Folder(path=path) | Deleted(path=path):
			return path
		case _:
			assert_never(changed)


def label_of(changed: ChangedPath) -> str:
	return f"{changed.path} (deleted)" if isinstance(changed, Deleted) else path_of(changed)


def folders_narrowed_to(
	cwd: Path | None, changed: tuple[ChangedPath, ...]
) -> tuple[ChangedPath, ...]:
	"""
	>>> folders_narrowed_to(Path("web"), (Folder("api"), Folder("web/b")))
	(Folder(path='web/b'),)
	>>> folders_narrowed_to(Path("a/b"), (Folder("a"), "z"))
	(Folder(path='a/b'), 'z')
	"""
	if cwd is None or cwd.is_absolute():
		return changed
	inside: Final = cwd.as_posix()

	def narrowed(entry: ChangedPath) -> tuple[ChangedPath, ...]:
		match entry:
			case Folder(path=path) if within(path, inside):
				return (entry,)
			case Folder(path=path):
				return (Folder(inside),) if within(inside, path) else ()
			case str() | Deleted():
				return (entry,)
			case _:
				assert_never(entry)

	return tuple(chain.from_iterable(map(narrowed, changed)))


def within(path: str, prefix: str) -> bool:
	"""
	>>> within("frontend/app.ts", "frontend"), within("frontendx/app.ts", "frontend")
	(True, False)
	>>> within("anywhere/at/all", ".")
	True
	"""
	base = PurePosixPath(prefix).parts
	return PurePosixPath(path).parts[: len(base)] == base
