# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import os
import posixpath
import sys
from itertools import accumulate, chain, islice
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Final, Literal, NamedTuple, TypeAlias

from .checkout import git_output
from .project import exists, is_nested_worktree

if sys.version_info >= (3, 11):
	from typing import assert_never
else:  # pragma: no cover
	from typing_extensions import assert_never

if TYPE_CHECKING:
	from collections.abc import Iterable, Iterator


class Folder(NamedTuple):
	path: str
	files: tuple[str, ...]
	root: Path | None = None


class File(NamedTuple):
	path: str
	root: Path


class Deleted(NamedTuple):
	path: str
	root: Path | None = None


ChangedPath: TypeAlias = str | File | Folder | Deleted
"""A `str` is a file whose project isn't known."""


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
	>>> found = to_changed([str(d / "src" / "a.py"), "b.py", tempfile.mkdtemp()], d)
	>>> found == (File("src/a.py", d.resolve()), File("b.py", d.resolve()))
	True
	>>> to_changed(["src"], d) == (Folder("src", ("src/a.py",), d.resolve()),)
	True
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
	resolved: Final = real(path)
	return resolved if exists(resolved) else real(path.parent) / path.name


def real(path: Path) -> Path:
	return Path(os.path.realpath(path))


def changed_at(
	root: Path, path: Path, source: Literal["typed", "event"]
) -> tuple[ChangedPath, ...] | None:
	"""`None` for a refused path."""
	if exists(path):
		if path == root or not path.is_relative_to(root) or (source == "event" and path.is_dir()):
			return ()
		inside: Final = path.relative_to(root).as_posix()
		return (
			Folder(inside, files_in(root, inside), root) if path.is_dir() else File(inside, root),
		)
	gone: Final = (path,) if source == "event" or os.path.lexists(path) else deleted_files(path)
	return (
		tuple(
			Deleted(file.relative_to(root).as_posix(), root)
			for file in gone
			if file.is_relative_to(root)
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


def files_in(root: Path, folder: str) -> tuple[str, ...]:
	"""
	>>> import tempfile
	>>> d = Path(tempfile.mkdtemp()); (d / "src").mkdir()
	>>> _ = (d / "src" / "a.py").write_text("")
	>>> files_in(d, "src"), files_in(d, ".")
	(('src/a.py',), ('src/a.py',))
	"""
	printed: Final = git_output(
		root / folder, "ls-files", "-z", "--cached", "--others", "--exclude-standard"
	)
	return tuple(
		sorted(
			set(
				walked(root, folder)
				if printed is None or (not printed and is_ignored(root))
				else chain.from_iterable(
					files_at(root, posixpath.normpath(f"{folder}/{name}"), folder)
					for name in printed.split("\0")
					if name
				)
			)
		)
	)


def is_ignored(root: Path) -> bool:
	return git_output(root, "check-ignore", ".") is not None


def files_at(root: Path, path: str, listed_from: str) -> tuple[str, ...]:
	entry: Final = f"{root}/{path}"
	if os.path.isfile(entry):  # noqa: PTH113  # a folder can hold many thousand files
		return (path,)
	return (
		files_in(root, path)
		if path != listed_from
		and os.path.isdir(entry)  # noqa: PTH112  # Path.is_dir raises for a link into a private folder before 3.14
		and not Path(entry).is_symlink()
		and not is_nested_worktree(Path(entry))
		else ()
	)


def walked(root: Path, folder: str) -> Iterator[str]:
	for directory, folders, files in islice(os.walk(root / folder), 1):
		yield from (
			posixpath.normpath(f"{folder}/{name}")
			for name in files
			if os.path.isfile(f"{directory}/{name}")  # noqa: PTH113  # like files_at
		)
		for name in folders:
			if not_vendored(name) and not (Path(directory) / name).is_symlink():
				yield from walked(root, posixpath.normpath(f"{folder}/{name}"))


def not_vendored(folder: str) -> bool:
	"""
	>>> [not_vendored(name) for name in ("src", ".venv", "node_modules", "__pycache__")]
	[True, False, False, False]
	"""
	return not folder.startswith(".") and folder not in {"node_modules", "__pycache__"}


def path_of(changed: ChangedPath) -> str:
	match changed:
		case str():
			return changed
		case File(path=path) | Folder(path=path) | Deleted(path=path):
			return path
		case _:
			assert_never(changed)


def names_of(changed: Iterable[ChangedPath]) -> tuple[str, ...]:
	"""
	>>> names_of(("a", Folder("b", ("b/c", "b/d")), "b/c", Deleted("e")))
	('a', 'b/c', 'b/d', 'e')
	"""
	return tuple(
		dict.fromkeys(
			chain.from_iterable(
				entry.files if isinstance(entry, Folder) else (path_of(entry),) for entry in changed
			)
		)
	)


def root_of(changed: Iterable[ChangedPath]) -> Path | None:
	return next((c.root for c in changed if not isinstance(c, str) and c.root is not None), None)


def label_of(changed: ChangedPath) -> str:
	return f"{changed.path} (deleted)" if isinstance(changed, Deleted) else path_of(changed)


def folders_narrowed_to(
	cwd: Path | None, changed: tuple[ChangedPath, ...]
) -> tuple[ChangedPath, ...]:
	"""
	>>> folders_narrowed_to(Path("web"), (Folder("api", ("api/a",)), Folder("web/b", ("web/b/c",))))
	(Folder(path='web/b', files=('web/b/c',), root=None),)
	>>> folders_narrowed_to(Path("a/b"), (Folder("a", ("a/x", "a/b/y")), "z"))
	(Folder(path='a/b', files=('a/b/y',), root=None), 'z')
	"""
	if cwd is None or cwd.is_absolute():
		return changed
	inside: Final = cwd.as_posix()

	def narrowed(entry: ChangedPath) -> tuple[ChangedPath, ...]:
		match entry:
			case Folder(path=path) if within(path, inside):
				return (entry,)
			case Folder(path=path, files=files, root=root):
				return (
					(Folder(inside, files_within(files, inside), root),)
					if within(inside, path)
					else ()
				)
			case str() | File() | Deleted():
				return (entry,)
			case _:
				assert_never(entry)

	return tuple(chain.from_iterable(map(narrowed, changed)))


def ancestors(path: str) -> Iterator[str]:
	"""
	>>> list(ancestors("a/b/c"))
	['.', 'a', 'a/b', 'a/b/c']
	"""
	return chain((".",), accumulate(path.split("/"), "{}/{}".format))


def files_within(files: tuple[str, ...], prefix: str) -> tuple[str, ...]:
	"""
	>>> files_within(("web/a", "webx/b", "web"), "./web/"), files_within(("a", "b/c"), ".")
	(('web/a', 'web'), ('a', 'b/c'))
	"""
	base: Final = PurePosixPath(prefix).as_posix()
	return (
		files
		if base == "."
		else tuple(file for file in files if file == base or file.startswith(f"{base}/"))
	)


def touches(changed: ChangedPath, prefix: str) -> bool:
	return within(path_of(changed), prefix) or (
		isinstance(changed, Folder) and within(prefix, changed.path)
	)


def within(path: str, prefix: str) -> bool:
	"""
	>>> within("frontend/app.ts", "frontend"), within("frontendx/app.ts", "frontend")
	(True, False)
	>>> within("anywhere/at/all", ".")
	True
	"""
	base = PurePosixPath(prefix).parts
	return PurePosixPath(path).parts[: len(base)] == base
