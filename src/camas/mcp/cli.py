# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import os
import sys
from typing import TYPE_CHECKING, Final, NamedTuple, NoReturn

if TYPE_CHECKING:
	from .scaffold import Launcher

HELP: Final = """\
camas mcp — serve this project's tasks to AI agents over the Model Context Protocol.

Usage:
  camas mcp [--plain]        run the MCP stdio server (rich output by default)
    [--root DIR]
  camas mcp init [--claude]  write this project's .mcp.json entry for the camas server;
    [--launcher uv|uvx|camas]  with --claude also configure Claude Code: .mcp.json +
                              the Stop hooks (fix + async nudge) + the subagent hooks
                              (PreToolUse: a camas tool acts on its caller's worktree;
                              SubagentStop: gate the subagent's work) + the tiered
                              camas-fixer agents + gate skill; --launcher forces
                              the launch strategy instead of auto-detecting
  camas mcp fix [--paths P]… run the registered agent fix node (Config.agent.fix) over the
    [--root DIR]              changed paths (--paths, else a piped PostToolBatch event; a Stop
                              event names none, so the whole tree) — the Stop fix hook;
                              no-op if unregistered
  camas mcp gate [task]     run the gate once, headless and read-only — print the verdict as
    [--paths P]… [--under D]  JSON, exit 0 (continue) / 2 (block); scope to --paths or a piped
    [--jobs N] [--nudge]      PostToolBatch event; a Stop event gates the whole tree (CI +
    [--nudge-exit N]          benchmark); --under takes a duration (5, 1.5s, 500ms, 2m, 1h);
    [--root DIR]              --nudge waits for the Stop fix, then emits the async Stop-hook
                              nudge text instead of the JSON verdict — at most once per prompt,
                              after any other nudge of this checkout, and exit 0 (no rewake) when
                              no check node or camas[mcp] is missing; --nudge-exit is the exit code
                              that wakes the agent (default 2)

A piped hook event's cwd picks the git worktree that fix and gate act on. On a Stop event, fix and
gate --nudge do nothing while a subagent is still working in that checkout: Claude Code sends
another Stop after it finishes.

Options:
  --rich        accepted for back-compat; rich output is the default
  --plain       disable rich output (opt out of the 2025-11-25 tool fields)
  --root DIR    the project directory (default: $CAMAS_PROJECT_DIR, else $CLAUDE_PROJECT_DIR,
                else the current directory)
  -h, --help    show this help

CAMAS_JOBS caps how many leaves fix, gate and the tools run at once, unless `jobs` is given.
"""


class ServeArgs(NamedTuple):
	plain: bool
	root: str | None


class ParsedServeArgs(NamedTuple):
	args: ServeArgs
	unexpected: tuple[str, ...]


def parse_serve_args(argv: list[str]) -> ParsedServeArgs:
	"""
	>>> parse_serve_args(["--plain", "--root", "../other", "--init"])
	ParsedServeArgs(args=ServeArgs(plain=True, root='../other'), unexpected=('--init',))
	"""
	import argparse

	parser = argparse.ArgumentParser(prog="camas mcp", add_help=False, allow_abbrev=False)
	parser.add_argument("--rich", action="store_true")
	parser.add_argument("--plain", action="store_true")
	parser.add_argument("--root", default=None, metavar="DIR")
	namespace, unexpected = parser.parse_known_args(argv)
	return ParsedServeArgs(ServeArgs(namespace.plain, namespace.root), tuple(unexpected))


def parse_launcher(argv: list[str]) -> Launcher | None:
	import argparse

	from .scaffold import LAUNCHERS

	parser = argparse.ArgumentParser(prog="camas mcp init", add_help=False, exit_on_error=False)
	parser.add_argument("--launcher", choices=LAUNCHERS, default=None)
	try:
		namespace, _ = parser.parse_known_args(argv)
	except argparse.ArgumentError as e:
		raise ValueError(f"camas mcp init: {e}") from None
	launcher: Launcher | None = namespace.launcher
	return launcher


def import_failure_diagnostic(
	exception: ImportError, executable: str, pythonpath: str | None
) -> str:
	"""
	>>> "pydantic_core" in import_failure_diagnostic(
	...     ModuleNotFoundError("No module named 'pydantic_core'", name="pydantic_core"),
	...     "/usr/bin/python3",
	...     None,
	... )
	True

	>>> "unset PYTHONPATH" in import_failure_diagnostic(
	...     ImportError("boom"), "/usr/bin/python3", "/leaked/path"
	... )
	True
	"""
	name = exception.name or str(exception)
	hint = (
		f"\n  PYTHONPATH is set ({pythonpath!r}) — a leaked PYTHONPATH (e.g. from a nix mkShell) "
		"can shadow camas[mcp]'s own dependencies. Try: unset PYTHONPATH"
		if pythonpath is not None
		else ""
	)
	return (
		f"camas mcp: failed to import {name!r} under {executable} — a broken or shadowed "
		f"install, not a missing camas[mcp] extra.{hint}"
	)


def report_import_failure(e: ImportError, *, feature_hint: str) -> NoReturn:
	if isinstance(e, ModuleNotFoundError) and e.name == "mcp":
		print(feature_hint, file=sys.stderr)
	else:
		print(
			import_failure_diagnostic(e, sys.executable, os.environ.get("PYTHONPATH")),
			file=sys.stderr,
		)
	sys.exit(2)


def main(argv: list[str]) -> None:
	if "-h" in argv or "--help" in argv:
		print(HELP)
		return
	if argv and argv[0] == "init":
		from .extra import extra_installed, missing_extra_error

		missing_extra = missing_extra_error(claude="--claude" in argv)
		if not extra_installed():
			print(missing_extra, file=sys.stderr)
			sys.exit(2)
		try:
			from .scaffold import write_claude, write_mcp_json
		except ImportError as e:
			report_import_failure(e, feature_hint=missing_extra)
		try:
			launcher = parse_launcher(argv[1:])
		except ValueError as e:
			print(str(e), file=sys.stderr)
			sys.exit(2)
		if "--claude" in argv:
			sys.exit(write_claude(argv[1:], launcher=launcher))
		if "--hooks" in argv:
			print(
				"warning: --hooks was removed; use `camas mcp init --claude` to write the hook, "
				"agent, and skill. Only .mcp.json will be written for this invocation.",
				file=sys.stderr,
			)
		sys.exit(write_mcp_json(argv[1:], launcher=launcher))
	if argv and argv[0] == "fix":
		from ..main.dispatch import fix_cli

		sys.exit(fix_cli(argv[1:]))
	if argv and argv[0] == "gate":
		try:
			from .serve import gate_cli
		except ImportError as e:
			if "--nudge" in argv:
				sys.exit(0)
			report_import_failure(e, feature_hint="camas mcp gate: requires feature camas[mcp]")
		sys.exit(gate_cli(argv[1:]))
	unexpected = parse_serve_args(argv).unexpected
	if unexpected:
		hint = " (did you mean 'camas mcp init'?)" if "--init" in unexpected else ""
		print(
			f"camas mcp: unexpected argument(s): {' '.join(unexpected)}{hint}\n"
			"Usage: camas mcp [--rich|--plain] [--root DIR]  or  camas mcp init [--claude]  "
			"(camas mcp --help for more)",
			file=sys.stderr,
		)
		sys.exit(2)
	try:
		from .serve import serve_stdio
	except ImportError as e:
		report_import_failure(e, feature_hint="camas mcp: requires feature camas[mcp]")

	serve_stdio(argv)
