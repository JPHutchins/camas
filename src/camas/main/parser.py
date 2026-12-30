# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import argparse
import functools
import importlib.metadata
import os
import re
import sys
from typing import TYPE_CHECKING, Any, Final

if sys.version_info >= (3, 11):
	from typing import assert_never
else:  # pragma: no cover
	from typing_extensions import assert_never

from ..core.color import BOLD_CYAN
from ..core.jobs import JOBS_UNIT
from ..core.render import color_on
from ..v0.config import Config
from .argv import parse_paths
from .check import describe_check_help
from .color import maybe_color
from .command import format_command_listing
from .effects import (
	default_effect_names,
	format_effects_expr,
	resolve_default_effects,
	wants_line_output,
)
from .format import (
	format_available_effects,
	format_load_error_hint,
	format_reference,
	format_task_summary_listing,
	format_try_hint,
	task_summary,
)
from .github_matrix import SHAPE_NAMES
from .state import EMPTY_STATE, UNCONFIGURED, ConfigNames, LoadErr, LoadOk, TasksState

if TYPE_CHECKING:
	from collections.abc import Mapping, Sequence

	from ..v0.effect import Effect
	from ..v0.task import TaskNode


def effects_help(config: Config, *, github: bool, line_output: bool = False) -> str:
	"""
	>>> effects_help(Config(), github=False)
	"tuple of Effect instances; pass with no value to list available Effects (default: (Termtree(),); (Status(output_mode='github'),) under GITHUB_ACTIONS=true)"
	>>> effects_help(Config(), github=True)
	"tuple of Effect instances; pass with no value to list available Effects (default: (Status(output_mode='github'),); (Termtree(),) off GitHub Actions)"
	"""
	active = format_effects_expr(
		resolve_default_effects(config, github=github, line_output=line_output)
	)
	other = format_effects_expr(
		resolve_default_effects(config, github=not github, line_output=line_output)
	)
	where = "under GITHUB_ACTIONS=true" if not github else "off GitHub Actions"
	default = active if active == other else f"{active}; {other} {where}"
	return (
		"tuple of Effect instances; pass with no value to list available Effects "
		f"(default: {_literal(default)})"
	)


def positional_help(
	config: Config, names: ConfigNames = UNCONFIGURED, *, github: bool, color: bool = False
) -> str:
	"""
	>>> from camas import Task
	>>> from camas.main.state import NamedTask
	>>> names = ConfigNames(default=NamedTask("greet", nested=False))
	>>> positional_help(Config(default_task=Task("echo hi", name="hi")), names, github=False)
	"name of a defined task, a camas expression, 'hook TASK [PATH...]', or 'mcp' (trailing '-- ARGS' append to a Task's command); with no argument, runs greet"
	>>> positional_help(Config(), github=False)
	"name of a defined task, a camas expression, 'hook TASK [PATH...]', or 'mcp' (trailing '-- ARGS' append to a Task's command)"
	"""
	base = "name of a defined task, a camas expression, 'hook TASK [PATH...]', or 'mcp' (trailing '-- ARGS' append to a Task's command)"
	bare = config.bare_task(github=github)
	if bare is None:
		return base
	label = (
		maybe_color(names.bare(github=github) or bare.name, BOLD_CYAN, color)
		if bare.name is not None
		else task_summary(bare, frozenset())
	)
	return f"{base}; with no argument, runs {_literal(label)}"


def _literal(help_text: str) -> str:
	"""
	>>> _literal("date +%d") % {}
	'date +%d'
	"""
	return help_text.replace("%", "%%")


def positive_jobs(raw: str) -> int:
	try:
		n = int(raw)
	except ValueError:
		raise argparse.ArgumentTypeError(f"--jobs expects an integer, got {raw!r}") from None
	if n < 1:
		raise argparse.ArgumentTypeError(f"--jobs must be >= 1, got {n}")
	return n


_DURATION: Final = re.compile(r"\s*(\d+(?:\.\d+)?)\s*(ms|s|m|h)?\s*")


def parse_duration(raw: str) -> float:
	"""
	Raises:
		ArgumentTypeError: when `raw` is not a positive duration.

	>>> parse_duration("1.5s")
	1.5
	>>> parse_duration("500ms")
	0.5
	>>> parse_duration("2m")
	120.0
	>>> parse_duration("3")
	3.0
	"""
	m = _DURATION.fullmatch(raw)
	if m is None:
		raise argparse.ArgumentTypeError(
			f"--under expects a duration like '1s', '500ms', '2m', got {raw!r}"
		)
	value = float(m.group(1))
	if value <= 0:
		raise argparse.ArgumentTypeError(f"--under must be positive, got {raw!r}")
	match m.group(2):
		case "ms":
			return value / 1000.0
		case "m":
			return value * 60.0
		case "h":
			return value * 3600.0
		case _:
			return value


def resolve_jobs(cli_jobs: int | None) -> int | None:
	if cli_jobs is not None:
		return cli_jobs
	raw = os.environ.get("CAMAS_JOBS")
	if not raw:
		return None
	try:
		n = int(raw)
	except ValueError:
		raise ValueError(f"CAMAS_JOBS expects a positive integer, got {raw!r}") from None
	if n < 1:
		raise ValueError(f"CAMAS_JOBS must be >= 1, got {n}")
	return n


class CamasArgumentParser(argparse.ArgumentParser):
	state: TasksState

	def format_help(self) -> str:
		color = color_on()
		config = (
			self.state.config
			if isinstance(self.state, LoadOk) and self.state.config is not None
			else Config()
		)
		github = os.environ.get("GITHUB_ACTIONS") == "true"
		line_output = wants_line_output()
		sections = [super().format_help().rstrip()]
		match self.state:
			case LoadOk(tasks=tasks, source=source) if tasks:
				sections.append(
					format_task_summary_listing(
						tasks,
						source,
						color=color,
						default_task_name=self.state.config_names.bare(github=github),
						camas_dir=config.camas_path(source.parent) if source is not None else None,
					)
				)
			case LoadErr(source=source, exception=exc):
				sections.append(format_load_error_hint(source, exc))
			case LoadOk():
				pass
			case _:
				assert_never(self.state)
		commands_listing = format_command_listing(
			self.state.commands if isinstance(self.state, LoadOk) else {}, color
		)
		if commands_listing:
			sections.append(commands_listing)
		effects: Mapping[str, type[Effect[Any]]] = (
			self.state.scope_effects if isinstance(self.state, LoadOk) else {}
		)
		effects_listing = format_available_effects(
			color=color,
			scope_effects=effects,
			default_effect_names=default_effect_names(
				config, github=github, line_output=line_output
			),
		)
		if effects_listing:
			sections.append(effects_listing)
		sections.append(format_try_hint(color))
		sections.append(format_reference(color))
		return "\n\n".join(sections) + "\n"

	def valued_flags(self) -> frozenset[str]:
		return frozenset(
			flag for action in self._actions if action.nargs != 0 for flag in action.option_strings
		)


def build_parser(
	state: TasksState = EMPTY_STATE, *, camas_version: bool = True
) -> CamasArgumentParser:
	"""
	>>> from camas import Task
	>>> from camas.main.state import LoadOk
	>>> parser = build_parser()
	>>> parser.parse_args(['Task("echo hi")']).expression
	'Task("echo hi")'
	>>> parser.parse_args(["--list"]).list
	True
	>>> "task | expression" in build_parser(LoadOk({"all": Task("x")}, None, {})).format_usage()
	True
	>>> build_parser().parse_args(["fix", "--paths", "a.py", "--paths", "b.py"]).paths
	['a.py', 'b.py']
	"""
	tasks_for_metavar: Mapping[str, TaskNode] = state.tasks if isinstance(state, LoadOk) else {}
	config: Final = (
		state.config if isinstance(state, LoadOk) and state.config is not None else Config()
	)
	github: Final = os.environ.get("GITHUB_ACTIONS") == "true"
	line_output: Final = wants_line_output()
	distribution: Final = importlib.metadata.metadata("camas")
	parser: Final = CamasArgumentParser(
		prog="camas",
		description=distribution["Summary"],
		formatter_class=argparse.RawDescriptionHelpFormatter,
		allow_abbrev=False,
	)
	parser.state = state
	parser.add_argument(
		"expression",
		nargs="?",
		metavar=expression_metavar(tasks_for_metavar),
		help=positional_help(
			config,
			state.config_names if isinstance(state, LoadOk) else UNCONFIGURED,
			github=github,
			color=color_on(),
		),
	)
	if camas_version:
		parser.add_argument(
			"--version",
			action="version",
			version=f"camas {distribution['Version']}",
			help="show camas's version and exit; after a task or command name, --version "
			"fills that node's version axis or param",
		)
	preview = parser.add_mutually_exclusive_group()
	preview.add_argument(
		"--dry-run",
		action="store_true",
		help="print the task tree without executing",
	)
	preview.add_argument(
		"--github-matrix",
		nargs="?",
		const="auto",
		default=None,
		choices=SHAPE_NAMES,
		metavar="SHAPE",
		help="emit the task's fan-out as GitHub Actions strategy.matrix JSON and exit "
		"(consume via fromJSON; ignores --paths/--under/--jobs/--effects). SHAPE is auto "
		"(default), axes (a matrix= cross product as object-of-arrays), variants (coupled "
		"cells as include: entries), or tasks (one job per child of a Parallel, dispatched "
		"by binding name) — pin it in the CI discover job so a tasks.py refactor that "
		"changes the emitted shape fails loudly instead of silently reshaping the matrix",
	)
	parser.add_argument(
		"--list",
		action="store_true",
		help="list all defined tasks and exit",
	)
	parser.add_argument(
		"--tree",
		action="store_true",
		help="print every defined task's expanded tree and exit",
	)
	parser.add_argument(
		"--check",
		action="store_true",
		help=describe_check_help(),
	)
	parser.add_argument(
		"--init",
		action="store_true",
		help="write a commented starter tasks.py into the current directory and exit",
	)
	parser.add_argument(
		"--verbose",
		action="store_true",
		help="with --init, scaffold the kitchen-sink template — every Task/Sequential/Pipe/"
		"Parallel/Config option worked and explained — instead of the minimal starter",
	)
	parser.add_argument(
		"--effects",
		nargs="?",
		default=None,
		const="",
		help=effects_help(config, github=github, line_output=line_output),
	)
	parser.add_argument(
		"--matrix",
		action="append",
		default=[],
		metavar="KEY=VAL[,VAL...]",
		help="override a matrix axis (repeatable; e.g. --matrix PY=3.13)",
	)
	parser.add_argument(
		"--jobs",
		type=positive_jobs,
		default=None,
		metavar="N",
		help=f"cap concurrently running leaves at N (also: CAMAS_JOBS); {JOBS_UNIT}. "
		"A throttle, not a speedup — the tree never runs wider than its own "
		"fan-out, so --jobs can only slow a run down; reach for it only when a "
		"wide matrix oversubscribes the machine (CPU/RAM/disk)",
	)
	parser.add_argument(
		"--under",
		type=parse_duration,
		default=None,
		metavar="DURATION",
		help="run only the task's leaves whose timed estimate fits DURATION (e.g. 1s, "
		"500ms, 2m), mutating leaves (formatters) first then the read-only rest in "
		"parallel; untimed leaves run (and are thereby measured), only leaves measured "
		"over budget are skipped — except a pipe kept whole for its untimed siblings, "
		"which runs its over-budget stages too — so a cold cache runs the whole tree. "
		"Operates on the named task, or the Config default when none is given",
	)
	parser.add_argument(
		"--paths",
		action="extend",
		type=parse_paths,
		default=None,
		metavar="PATH[,PATH...]",
		help="scope the run to these changed paths (repeatable): inject them into each "
		"leaf's {paths} and drop leaves that match none (a leaf's when= predicate also "
		"prunes on no match), e.g. camas check --paths src/a.py. Paths start at the current "
		"folder; one that doesn't exist is an error, unless git knows it as deleted. "
		"The camas_gate MCP tool scopes the agent fix node and the checks this way",
	)
	return parser


@functools.cache
def valued_flags() -> frozenset[str]:
	"""
	>>> sorted(valued_flags())
	['--effects', '--github-matrix', '--jobs', '--matrix', '--paths', '--under']
	"""
	return build_parser().valued_flags()


RESERVED_FLAGS: Final = frozenset(
	{
		"help",
		"version",
		"dry-run",
		"github-matrix",
		"list",
		"tree",
		"check",
		"init",
		"verbose",
		"effects",
		"matrix",
		"jobs",
		"under",
		"paths",
	}
)


RESERVED_DESTS: Final = frozenset(f.replace("-", "_") for f in RESERVED_FLAGS) | {"expression"}

NODE_VERSION: Final = "version"


def normalize_github_matrix(argv: Sequence[str]) -> list[str]:
	"""
	>>> normalize_github_matrix(["--github-matrix", "check"])
	['--github-matrix=auto', 'check']
	>>> normalize_github_matrix(["--github-matrix", "tasks"])
	['--github-matrix', 'tasks']
	>>> normalize_github_matrix(["check", "--github-matrix"])
	['check', '--github-matrix=auto']
	>>> normalize_github_matrix(["--github-matrix=axes"])
	['--github-matrix=axes']
	"""

	def pinned(index: int, arg: str) -> str:
		follows = argv[index + 1] if index + 1 < len(argv) else ""
		return (
			"--github-matrix=auto"
			if arg == "--github-matrix" and follows not in SHAPE_NAMES
			else arg
		)

	return [pinned(i, arg) for i, arg in enumerate(argv)]


def is_reserved_axis(name: str) -> bool:
	"""
	>>> is_reserved_axis("PY"), is_reserved_axis("dry_run"), is_reserved_axis("dry-run")
	(False, True, True)
	>>> is_reserved_axis("version")
	False
	"""
	dest: Final = name.lower().replace("-", "_")
	return dest in RESERVED_DESTS and dest != NODE_VERSION


def expression_metavar(tasks: Mapping[str, TaskNode] | None) -> str:
	return "task | expression | hook | mcp" if tasks else "expression | hook | mcp"
