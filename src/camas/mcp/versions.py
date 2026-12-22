# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import re
import shlex
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import TYPE_CHECKING, Final

from ..main.pep723 import camas_requirement_from, version_specifier

if TYPE_CHECKING:
	from collections.abc import Sequence

	from .scaffold import Launcher


def outdated_project_error(
	launch: tuple[Launcher, Sequence[str]], *, uv_root: Path, launcher: Launcher | None
) -> str | None:
	"""Why hooks written by the running camas would not run under `launch`, when that camas is
	older.
	"""
	command, args = launch
	running: Final = running_version()
	project: Final = (
		None if running is None else older_project_camas((command, *args), running, uv_root)
	)
	if project is None:
		return None
	forced: Final = () if launcher is None else ("--launcher", launcher)
	return (
		f"error: this project runs {project}, older than the camas {running} writing its hooks, "
		"and cannot run them.\n"
		"  Update the project's camas, or run "
		f"`{shlex.join((command, *args, 'init', '--claude', *forced))}`, whose hooks fit it."
	)


def older_project_camas(argv: Sequence[str], running: str, uv_root: Path) -> str | None:
	match argv:
		case ["uvx", requirement, *_]:
			return older_requirement(requirement, running)
		case ["uv", "run", "camas", *_]:
			return older_locked(uv_root / "uv.lock", running)
		case ["uv", "run", script, *_]:
			return older_locked(Path.cwd() / f"{script}.lock", running) or older_requirement(
				camas_requirement_from(Path.cwd() / script), running
			)
		case _:
			return None


def older_requirement(requirement: str | None, running: str) -> str | None:
	specifier: Final = None if requirement is None else version_specifier(requirement)
	return requirement if specifier is not None and allows_only_older(specifier, running) else None


def older_locked(lock: Path, running: str) -> str | None:
	try:
		locked: Final = locked_versions(lock.read_text(encoding="utf-8"))
	except (OSError, ValueError):
		return None
	return (
		f"camas {', '.join(locked)}"
		if locked and all(allows_only_older(f"=={one}", running) for one in locked)
		else None
	)


_LOCKED_CAMAS_RE: Final = re.compile(
	r'^\[\[package\]\]\nname = "camas"\nversion = "([^"]+)"', re.MULTILINE
)


def locked_versions(uv_lock: str) -> tuple[str, ...]:
	r"""
	>>> locked_versions('[[package]]\nname = "camas"\nversion = "0.1.33"\nsource = {}\n')
	('0.1.33',)
	>>> locked_versions('[[package]]\nname = "camas"\nsource = { editable = "." }\n')
	()
	"""
	return tuple(_LOCKED_CAMAS_RE.findall(uv_lock))


def allows_only_older(specifier: str, running: str) -> bool:
	"""
	>>> [allows_only_older(s, "0.1.34") for s in ("==0.1.33", "<0.1.34", ">=0.1.30,<=0.1.33")]
	[True, True, True]
	>>> [allows_only_older(s, "0.1.34") for s in ("==0.1.35", ">0.1.34", "<=0.1.34", "~=0.1.8")]
	[False, False, False, False]
	>>> allows_only_older("==0.1.33; python_version >= '3.10'", "0.1.34")
	True
	"""
	return any(
		clause.startswith(("==", "<"))
		and not version_satisfies(running, clause)
		and version_satisfies(running, f">={clause.lstrip('=<')}")
		for clause in map(str.strip, specifier.partition(";")[0].split(","))
	)


_RELEASE_VERSION_RE: Final = re.compile(r"\d+(?:\.\d+)*")


def installed_version_spec(installed: str) -> str:
	"""
	>>> installed_version_spec("0.1.18")
	'camas[mcp]==0.1.18'

	>>> installed_version_spec("0.1.22.dev3+g09f0fca")
	'camas[mcp]'
	"""
	return f"camas[mcp]=={installed}" if _RELEASE_VERSION_RE.fullmatch(installed) else "camas[mcp]"


def running_version() -> str | None:
	try:
		return version("camas")
	except PackageNotFoundError:
		return None


def version_satisfies(running: str, specifier: str) -> bool:
	for op in ("==", ">=", "<=", ">", "<"):
		if specifier.startswith(op):
			pinned = specifier[len(op) :].strip()
			try:
				return _op(op, _parse(running), _parse(pinned))
			except ValueError:
				return True
	return True


def _parse(version: str) -> tuple[int, ...]:
	for sep in ("+", "a", "b", "rc", "dev", "post"):
		idx = version.find(sep)
		if idx >= 0:
			version = version[:idx]
	return tuple(int(p) for p in version.strip().split(".") if p)


def _op(operator: str, a: tuple[int, ...], b: tuple[int, ...]) -> bool:
	n = max(len(a), len(b))
	a = a + (0,) * (n - len(a))
	b = b + (0,) * (n - len(b))
	if operator == "==":
		return a == b
	if operator == ">=":
		return a >= b
	if operator == "<=":
		return a <= b
	if operator == ">":
		return a > b
	return a < b
