# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import sys
from itertools import chain
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Final, NamedTuple, TypeAlias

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


def to_changed(raw: Iterable[str], base: Path) -> tuple[ChangedPath, ...] | None:
	"""`()` for the whole project, `None` when no path is in it.

	>>> import tempfile
	>>> d = Path(tempfile.mkdtemp()); (d / "src").mkdir()
	>>> _ = (d / "src" / "a.py").write_text(""); _ = (d / "b.py").write_text("")
	>>> to_changed([str(d / "src" / "a.py"), "b.py", "/elsewhere/x.py"], d)
	('src/a.py', 'b.py')
	>>> to_changed(["src"], d)
	(Folder(path='src'),)
	>>> to_changed([], d), to_changed(["b.py", "."], d), to_changed([".."], d)
	((), (), ())
	>>> to_changed(["", "  "], d) is None
	True
	"""
	root: Final = base.resolve()
	entries: Final = tuple(raw)
	paths: Final = tuple((root / entry).resolve() for entry in entries if entry.strip())
	if not entries or any(root.is_relative_to(path) for path in paths):
		return ()
	return (
		tuple(
			chain.from_iterable(
				changed_at(root, path.relative_to(root).as_posix())
				for path in paths
				if path.is_relative_to(root)
			)
		)
		or None
	)


def changed_at(root: Path, path: str) -> tuple[ChangedPath, ...]:
	if (root / path).is_dir():
		return (Folder(path),)
	if exists(root / path):
		return (path,)
	return deleted_at(root, path) or (path,)


def deleted_at(root: Path, path: str) -> tuple[Deleted, ...]:
	missing: Final = root / path
	directory: Final = next(parent for parent in missing.parents if parent.is_dir())
	name: Final = missing.relative_to(directory).as_posix()
	return tuple(
		Deleted((directory / known).relative_to(root).as_posix())
		for known in dict.fromkeys(
			(
				*listed(directory, "--literal-pathspecs", "ls-files", "-z", "--", name),
				*listed(directory, "ls-tree", "-r", "-z", "--name-only", "HEAD", "--", name),
			)
		)
	)


def listed(directory: Path, *args: str) -> tuple[str, ...]:
	return tuple(filter(None, (git_output(directory, *args) or "").split("\0")))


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
