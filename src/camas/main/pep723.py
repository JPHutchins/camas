# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import re
import sys
from typing import TYPE_CHECKING, Final, cast

if TYPE_CHECKING:
	from pathlib import Path

if sys.version_info >= (3, 11):
	import tomllib
else:  # pragma: no cover
	import tomli as tomllib

_CAMAS_REQ_RE: Final = re.compile(
	r"^(?i:camas)"
	r"(?:\[(?P<extras>[^\]]*)\])?"
	r"(?P<spec>(?:~=|==|!=|<=|>=|<|>|===).*)?$"
)


def parse_camas_requirement(source: str) -> str | None:
	"""
	>>> parse_camas_requirement('''# /// script
	... # dependencies = ["camas>=0.1.8"]
	... # ///''')
	'camas>=0.1.8'

	>>> parse_camas_requirement('''# /// script
	... # dependencies = ["other-pkg"]
	... # ///''') is None
	True

	>>> parse_camas_requirement('no block here') is None
	True

	>>> parse_camas_requirement('''# /// script
	... # dependencies = ["camas[mcp]==0.1.18", "pytest"]
	... # ///''')
	'camas[mcp]==0.1.18'

	>>> parse_camas_requirement('''# /// script
	... # dependencies = ["camas"]
	... # ///''')
	'camas'
	"""
	in_block = False
	toml_lines: list[str] = []

	for line in source.splitlines():
		stripped = line.rstrip("\n\r")
		if not in_block:
			if stripped.strip() == "# /// script":
				in_block = True
			continue
		if stripped.strip() == "# ///":
			break
		if stripped.startswith("# "):
			toml_lines.append(stripped[2:])
		elif stripped.startswith("#"):
			toml_lines.append(stripped[1:])

	if not toml_lines:
		return None

	try:
		data: dict[str, object] = tomllib.loads("\n".join(toml_lines))
	except tomllib.TOMLDecodeError:
		return None

	deps = data.get("dependencies")
	if not isinstance(deps, list):
		return None

	for dep in cast("list[object]", deps):
		if isinstance(dep, str) and _CAMAS_REQ_RE.match(dep):
			return dep

	return None


def camas_requirement_from(path: Path) -> str | None:
	try:
		source = path.read_text(encoding="utf-8")
	except OSError:
		return None
	return parse_camas_requirement(source)


_EXTRAS_WITH_MCP: Final = frozenset({"mcp", "all"})


def has_mcp_extra(req: str) -> bool:
	"""
	>>> has_mcp_extra("camas[check, MCP]==1"), has_mcp_extra("camas[all]")
	(True, True)
	>>> has_mcp_extra("camas>=0.1.8"), has_mcp_extra("camas[check]")
	(False, False)

	Raises:
		ValueError: not a camas requirement.
	"""
	m = _CAMAS_REQ_RE.match(req)
	if m is None:
		raise ValueError(f"Not a camas requirement: {req!r}")
	return not _EXTRAS_WITH_MCP.isdisjoint(
		extra.strip().lower() for extra in (m.group("extras") or "").split(",")
	)


def with_mcp_extra(req: str) -> str:
	"""
	>>> with_mcp_extra('camas>=0.1.8')
	'camas[mcp]>=0.1.8'

	>>> with_mcp_extra('camas[mcp]==1')
	'camas[mcp]==1'

	>>> with_mcp_extra('camas[test]==1')
	'camas[test,mcp]==1'

	>>> with_mcp_extra('camas')
	'camas[mcp]'

	>>> with_mcp_extra('camas[check,test]>=0.1')
	'camas[check,test,mcp]>=0.1'

	Raises:
		ValueError: not a camas requirement.
	"""
	m = _CAMAS_REQ_RE.match(req)
	if m is None:
		raise ValueError(f"Not a camas requirement: {req!r}")
	extras_str = m.group("extras")
	spec = m.group("spec") or ""
	if extras_str is None:
		return f"camas[mcp]{spec}"
	extras = [e.strip() for e in extras_str.split(",")]
	if "mcp" not in extras:
		extras.append("mcp")
	return f"camas[{','.join(extras)}]{spec}"


def version_specifier(req: str) -> str | None:
	"""
	>>> version_specifier('camas[mcp]>=0.1.8')
	'>=0.1.8'

	>>> version_specifier('camas[mcp]==0.1.18')
	'==0.1.18'

	>>> version_specifier('camas') is None
	True
	>>> version_specifier('camas[test]') is None
	True

	Raises:
		ValueError: not a camas requirement.
	"""
	m = _CAMAS_REQ_RE.match(req)
	if m is None:
		raise ValueError(f"Not a camas requirement: {req!r}")
	spec = m.group("spec")
	return spec or None
