# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import importlib
import os
import sys
from itertools import chain
from pathlib import Path
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
	from types import ModuleType


def evict_project_modules(directory: Path) -> None:
	for name in project_modules(directory):
		sys.modules.pop(name, None)
	importlib.invalidate_caches()


def project_modules(directory: Path) -> tuple[str, ...]:
	project: Final = directory.resolve()
	installed: Final = tuple(
		prefix
		for prefix in (Path(sys.prefix).resolve(), Path(sys.base_prefix).resolve())
		if prefix.is_relative_to(project)
	)
	directories_by_name: Final = {
		name: module_directories(module)
		for name, module in tuple(sys.modules.items())
		if name.partition(".")[0] not in ("camas", "__main__")
	}
	project_directories: Final = frozenset(
		directory
		for directory in frozenset(chain.from_iterable(directories_by_name.values()))
		if is_project_source(Path(directory), project, installed)
	)
	return tuple(
		name
		for name, directories in directories_by_name.items()
		if directories and directories <= project_directories
	)


def module_directories(module: ModuleType | None) -> frozenset[str]:
	"""
	>>> from types import ModuleType
	>>> module_directories(None) | module_directories(ModuleType("built_in"))
	frozenset()
	>>> namespace = ModuleType("namespace")
	>>> namespace.__path__ = [str(Path.cwd())]
	>>> module_directories(namespace) == {str(Path.cwd())}
	True
	"""
	file: Final = getattr(module, "__file__", None)
	return frozenset(
		location if file is None else location.rpartition(os.sep)[0]
		for location in (getattr(module, "__path__", ()) if file is None else (file,))
		if isinstance(location, str)
	)


def is_project_source(directory: Path, project: Path, installed: tuple[Path, ...]) -> bool:
	"""
	>>> root = Path.cwd().resolve()
	>>> is_project_source(root / "tools", root, ())
	True
	>>> is_project_source(root / "venv", root, (root / "venv",))
	False
	>>> is_project_source(root / "site-packages", root, ())
	False
	>>> is_project_source(root.parent, root, ())
	False
	>>> is_project_source(Path("tools"), root, ())
	False
	"""
	resolved: Final = directory.resolve()
	return (
		directory.is_absolute()
		and resolved.is_relative_to(project)
		and "site-packages" not in resolved.relative_to(project).parts
		and not any(resolved.is_relative_to(prefix) for prefix in installed)
	)
