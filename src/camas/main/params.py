# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import argparse
from contextlib import suppress
from typing import TYPE_CHECKING, Final

from ..core.params import Surface, filled, spelled
from ..v0.command import Required

if TYPE_CHECKING:
	from collections.abc import Mapping, Sequence

	from ..v0.command import AnyParam, Command, ParamValue


PARAM_DEST: Final = "param:"


def flag_spellings(name: str) -> tuple[str, ...]:
	"""
	>>> flag_spellings("chip"), flag_spellings("dry_chip")
	(('--chip',), ('--dry-chip', '--dry_chip'))
	"""
	return tuple(dict.fromkeys((spelled(name, Surface.CLI), f"--{name}")))


def add_param_flags(parser: argparse.ArgumentParser, params: Mapping[str, AnyParam]) -> None:
	for name in params:
		parser.add_argument(
			*flag_spellings(name),
			dest=f"{PARAM_DEST}{name}",
			default=None,
			metavar="VALUE",
			help=argparse.SUPPRESS,
		)


def reject_unknown_flags(parser: argparse.ArgumentParser, extras: Sequence[str]) -> None:
	unknown: Final = unknown_flags(extras)
	if unknown:
		parser.error(f"unrecognized arguments: {' '.join(unknown)}")


def unknown_flags(extras: Sequence[str]) -> tuple[str, ...]:
	"""
	>>> unknown_flags(["0.1.31", "-5", "-.5", "-1e5", "-inf", "-", "--bogus", "-x"])
	('--bogus', '-x')
	"""
	return tuple(token for token in extras if token.startswith("-") and not is_value(token))


def is_value(token: str) -> bool:
	"""
	>>> is_value("-"), is_value("-1e5"), is_value("-nan"), is_value("-x"), is_value("-1x")
	(True, True, True, False, False)
	"""
	if token == "-":
		return True
	with suppress(ValueError):
		float(token)
		return True
	return False


def cli_values(
	name: str, command: Command, args: argparse.Namespace, positional: Sequence[str]
) -> dict[str, ParamValue]:
	"""
	>>> import argparse
	>>> from camas.v0.command import Command, Param
	>>> release = Command("release {version}", params={"version": Param(str)})
	>>> cli_values("release", release, argparse.Namespace(**{"param:version": "1.2"}), ())
	{'version': '1.2'}
	>>> cli_values("release", release, argparse.Namespace(), ("1.3",))
	{'version': '1.3'}
	"""
	keyword: Final = {
		param: value
		for param in command.params
		if (value := getattr(args, f"{PARAM_DEST}{param}", None)) is not None
	}
	return filled(name, command.params, positional, keyword, Surface.CLI)


def usage_params(params: Mapping[str, AnyParam]) -> str:
	"""
	>>> from camas.v0.command import Param
	>>> usage_params({"version": Param(str), "chip": Param(str, "nrf52840")})
	' version [chip]'
	"""
	return "".join(
		f" {name}" if isinstance(param.default, Required) else f" [{name}]"
		for name, param in params.items()
	)


def params_listing(params: Mapping[str, AnyParam]) -> tuple[str, ...]:
	"""
	>>> from camas.v0.command import Param
	>>> for line in params_listing(
	...     {"version": Param(str, help="the version"), "count": Param(int, 3)}
	... ):
	...     print(line)
	params (by position, or by flag):
	  --version  str, required  the version
	  --count    int, default 3
	>>> params_listing({})
	()
	"""
	if not params:
		return ()
	flags: Final = {name: spelled(name, Surface.CLI) for name in params}
	width: Final = max(map(len, flags.values()))
	return (
		"params (by position, or by flag):",
		*(
			"  "
			+ "  ".join(
				(
					flags[name].ljust(width),
					f"{param.type.__name__}, {described_default(param)}",
					*((param.help,) if param.help is not None else ()),
				)
			)
			for name, param in params.items()
		),
	)


def described_default(param: AnyParam) -> str:
	match param.default:
		case Required():
			return "required"
		case default:
			return f"default {default!r}"
