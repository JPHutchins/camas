# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import argparse
import asyncio
import importlib
import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, cast

if sys.version_info >= (3, 11):
	from typing import assert_never
else:  # pragma: no cover
	from typing_extensions import assert_never

from ..core import timings
from ..core.budget import BudgetRun, NothingToRun, outcome_lines, plan_under, resolve_budget
from ..core.changed import to_changed
from ..core.execution import run
from ..core.gate import strip_agent_only_pipes
from ..core.hook_event import NO_EVENT, event_from_stdin, record_settled, record_settling
from ..core.matrix import (
	empty_variant_labels,
	expand_matrix,
	override_matrix,
	unfilled_required_axes,
)
from ..core.project import event_base, occupied, project_base, search_path
from ..core.render import color_on, print_tree, render_tree_lines
from ..core.scope import coverage_message, with_default_paths
from ..core.stop import dying_of_signals
from ..core.task import did_you_mean
from ..v0.command import NEVER_COMPOSES, surfaced_params
from ..v0.config import Config
from .argv import (
	NAME_LIKE,
	apply_passthrough,
	parse_axis_values,
	parse_matrix_kv,
	parse_paths,
)
from .command import (
	command_name,
	composed_command,
	format_command_listing,
	placeholder_warnings,
	print_command_help,
	print_command_trees,
	run_command_cli,
)
from .compose import load_py_tasks_state, state_from_scope
from .effects import (
	default_effect_names,
	keyed_to_run,
	resolve_effects,
	wants_line_output,
	wants_mcp_hint,
)
from .expression import parse_expression
from .flags import add_node_flags, version_after_name
from .format import (
	format_empty_variants_error,
	format_load_error_hint,
	format_required_axes_error,
	print_available_effects,
	print_task_help,
	print_task_summary_listing,
	print_task_trees,
)
from .github_matrix import emit as emit_github_matrix
from .hook import HookArgv, refuse_command, split_hook
from .init import write_starter_tasks_py
from .params import reject_unknown_flags
from .parser import build_parser, normalize_github_matrix, resolve_jobs
from .state import EMPTY_STATE, LoadErr, LoadOk, TasksState
from .tasks import load_tasks

if TYPE_CHECKING:
	import io
	from collections.abc import Mapping, Sequence

	from ..core.changed import ChangedPath
	from ..core.completion import RunResult
	from ..core.stop import Stop
	from ..v0.command import Command
	from ..v0.effect import Effect
	from ..v0.task import TaskNode


def dispatch_arg(
	arg: str, tasks: Mapping[str, TaskNode], commands: Mapping[str, Command] | None = None
) -> TaskNode:
	for candidate in (arg, arg.replace("-", "_")):
		if candidate in tasks:
			return tasks[candidate]
	if NAME_LIKE.match(arg):
		names = (*tasks, *(commands or {}))
		known = ", ".join(sorted(names)) or "none"
		print(
			f"error: no task named {arg!r}{did_you_mean(arg, names)} (known: {known})",
			file=sys.stderr,
		)
		sys.exit(2)
	composed: Final = composed_command(arg, commands or {})
	if composed is not None:
		print(f"error: {composed!r} is a Command: {NEVER_COMPOSES}", file=sys.stderr)
		sys.exit(2)
	return parse_expression(arg, tasks=tasks)


def run_under(
	source: TaskNode,
	budget_s: float,
	*,
	changed: tuple[ChangedPath, ...],
	camas_dir: Path | None,
	effects: Sequence[Effect[Any]],
	jobs: int | None,
	dry_run: bool,
	passthrough: tuple[str, ...],
	base: Path | None = None,
	leaf_color: bool = True,
) -> int:
	if passthrough:
		print("error: -- passthrough args cannot be combined with --under", file=sys.stderr)
		return 2
	outcome = resolve_budget(
		plan_under(
			source,
			budget_s,
			timings.load(camas_dir) if camas_dir is not None else {},
			changed,
		),
		camas_dir,
		changed,
	)
	for line in outcome_lines(outcome):
		print(line)
	match outcome:
		case NothingToRun():
			return 0
		case BudgetRun(keying=observed):
			scoped = observed.node
			assert scoped is not None
			if dry_run:
				print_tree(with_default_paths(scoped), show_cmd=True)
				return 0
			return finish_run(
				asyncio.run(
					run(
						scoped,
						effects=keyed_to_run(tuple(effects), observed),
						jobs=jobs,
						base=base,
						leaf_color=leaf_color,
						identities=observed.identities,
					)
				)
			)
		case _:
			assert_never(outcome)


def finish_run(result: RunResult) -> int:
	if result.interrupt_count:
		print_interrupt_banner(result.interrupt_count)
	return result.returncode


def fix_cli(argv: list[str]) -> int:
	parser = argparse.ArgumentParser(
		prog="camas mcp fix", description="Run the registered agent fix node."
	)
	parser.add_argument("--root", default=None, metavar="DIR", help="project directory to fix")
	parser.add_argument(
		"--paths",
		action="extend",
		type=parse_paths,
		default=[],
		metavar="PATH[,PATH...]",
		help="changed paths to scope to (repeatable, comma-separated)",
	)
	parser.add_argument(
		"--dry-run",
		action="store_true",
		default=False,
		help="print the resolved path-scoped leaf plan without executing",
	)
	args = parser.parse_args(argv)
	event: Final = event_from_stdin() if not args.paths else NO_EVENT
	try:
		base = event_base(project_base(args.root), event)
	except ValueError as e:
		print(f"camas mcp fix: {e}", file=sys.stderr)
		return 2
	if occupied(base, event):
		return 0
	marked: Final = NO_EVENT if args.dry_run else event
	with dying_of_signals() as stop:
		try:
			record_settling(marked)
			code = _fix(base, tuple(args.paths), event.changed, stop, dry_run=args.dry_run)
			return code if event == NO_EVENT else 0
		finally:
			stop.hold()
			record_settled(marked)


def _fix(
	start: Path,
	paths: tuple[str, ...],
	stdin: tuple[str, ...] | None,
	stop: Stop,
	*,
	dry_run: bool,
) -> int:
	state, _ = resolve_tasks_source([], start)
	if not isinstance(state, LoadOk) or state.config is None:
		return 0
	node = state.config.gate_fix()
	if node is None:
		return 0
	try:
		jobs: Final = resolve_jobs(None)
	except ValueError as e:
		print(f"camas mcp fix: {e}", file=sys.stderr)
		return 2
	base = state.source.parent if state.source is not None else start
	if not paths and stdin is not None and not stdin:
		return 0
	requested = paths or (stdin or ())
	try:
		changed = to_changed(requested, base, source="typed" if paths else "event")
	except ValueError as e:
		print(f"camas mcp fix: --paths: {e}", file=sys.stderr)
		return 2
	if changed is None:
		if dry_run:
			print(coverage_message(requested))
		return 0
	expanded = expand_matrix(strip_agent_only_pipes(node))
	keying: Final = timings.observed(state.config.camas_path(base), expanded, changed)
	if dry_run:
		if keying.node is None:
			print(coverage_message(changed))
		else:
			plan = "\n".join(
				render_tree_lines(with_default_paths(keying.node), show_cmd=True, color=False)
			)
			print(f"Dry run — resolved path-scoped plan, nothing executed:\n{plan}")
		return 0
	if keying.node is None:
		return 0
	result = asyncio.run(
		stop.cancelling(
			run(
				keying.node,
				effects=(),
				jobs=jobs,
				interactive=False,
				base=base,
				leaf_color=state.config.leaf_color,
				identities=keying.identities,
			)
		)
	)
	keying.record(result)
	return 0


def print_interrupt_banner(count: int) -> None:
	from ..core.color import RESET, WHITE
	from ..core.render import color_on

	line = f"Ctrl-C ({count}) received - exiting"
	print(f"{WHITE}{line}{RESET}" if color_on() else line)


def mcp_cli_hint() -> str:
	return (
		"camas: prefer the camas MCP tools (camas_run / camas_gate / camas_list / camas_check / "
		"camas_docs) over this CLI — they return structured JSON, not a terminal stream meant for "
		"a human. Silence: CAMAS_NO_MCP_HINT=1"
	)


def reconfigure_stdio_utf8() -> None:
	for stream in (sys.stdout, sys.stderr):
		cast("io.TextIOWrapper", stream).reconfigure(encoding="utf-8", errors="replace")


def run_cli(scope: Mapping[str, object]) -> None:
	"""Run the camas CLI against a `tasks.py`'s `globals()`, for `uv run tasks.py`."""
	reconfigure_stdio_utf8()
	argv = sys.argv[1:]
	if argv and argv[0] == "mcp":
		importlib.import_module("camas.mcp.cli").main(argv[1:])
		return
	dispatch(state_from_scope(scope))


def exit_for_load_err(err: LoadErr) -> None:
	from .check import report_eval_error

	sys.exit(report_eval_error(err.source, err.exception))


def dispatch(state: TasksState, argv: list[str] | None = None) -> None:
	split: Final = split_hook(sys.argv[1:] if argv is None else argv)
	head: Final = normalize_github_matrix(split.head)
	tasks: Mapping[str, TaskNode] = state.tasks if isinstance(state, LoadOk) else {}
	commands: Mapping[str, Command] = state.commands if isinstance(state, LoadOk) else {}
	head_command: Final = command_name(split.head[0], commands) if split.head else None

	if wants_mcp_hint() and head_command is None and not isinstance(split, HookArgv):
		print(mcp_cli_hint(), file=sys.stderr)

	if len(split.head) >= 2 and any(a in ("-h", "--help") for a in split.head[1:]):
		if split.head[0] in tasks:
			print_task_help(split.head[0], tasks[split.head[0]])
			sys.exit(0)
		if head_command is not None:
			print_command_help(split.head[0], commands[head_command])
			sys.exit(0)

	node_version: Final = version_after_name(head)
	parser: Final = build_parser(state, camas_version=not node_version)

	lenient_args: Final = parser.parse_known_args(head)[0]
	if isinstance(split, HookArgv) and lenient_args.expression is None:
		parser.error("hook needs a task: camas hook TASK [PATH...]")
	if lenient_args.init:
		strict_args = parser.parse_args(head)
		sys.exit(write_starter_tasks_py(Path.cwd(), verbose=strict_args.verbose))
	if lenient_args.verbose:
		print(
			"warning: --verbose only applies to --init; ignoring it for this run", file=sys.stderr
		)

	match state:
		case LoadErr() as err:
			args, extras = parser.parse_known_args(head)
			if args.expression is None and extras:
				parser.error(f"unrecognized arguments: {' '.join(extras)}")
			if args.list or args.tree:
				print(format_load_error_hint(err.source, err.exception))
				sys.exit(0)
			if args.effects == "":
				print_available_effects(
					{},
					default_effect_names(
						Config(),
						github=os.environ.get("GITHUB_ACTIONS") == "true",
						line_output=wants_line_output(),
					),
				)
				sys.exit(0)
			exit_for_load_err(err)

		case LoadOk(
			tasks=tasks,
			source=source,
			scope_effects=scope_effects,
			config=config,
			naming_warnings=naming_warnings,
			commands=commands,
		):
			in_github: Final = os.environ.get("GITHUB_ACTIONS") == "true"
			line_output: Final = wants_line_output()
			effective_config: Final = config if config is not None else Config()
			camas_dir: Final = (
				effective_config.camas_path(source.parent) if source is not None else None
			)
			default_node: Final = effective_config.bare_task(github=in_github)
			axis_node: Final = (
				tasks[lenient_args.expression]
				if isinstance(lenient_args.expression, str) and lenient_args.expression in tasks
				else default_node
			)
			named_command: Final = (
				command_name(lenient_args.expression, commands)
				if isinstance(lenient_args.expression, str)
				else None
			)
			command: Final = commands[named_command] if named_command is not None else None
			augmented_axes: Final = add_node_flags(
				parser,
				axis_node,
				surfaced_params(command) if command is not None else {},
				node_version=node_version,
			)
			args, extras = (
				parser.parse_known_args(head)
				if isinstance(split, HookArgv) or command is not None
				else (parser.parse_args(head), [])
			)
			reject_unknown_flags(parser, extras)

			if args.list:
				print_task_summary_listing(
					tasks,
					source,
					default_task_name=state.config_names.bare(github=in_github),
					camas_dir=camas_dir,
				)
				if commands:
					print(f"\n{format_command_listing(commands, color=color_on())}")
				sys.exit(0)

			if args.tree:
				print_task_trees(tasks, source, camas_dir=camas_dir)
				print_command_trees(commands)
				sys.exit(0)

			if args.check:
				from .check import (
					pep723_run_cli_warning,
					run_typecheck_only,
					scoping_warnings,
					unresolved_dispatch_warnings,
					unsatisfiable_declaration_warnings,
				)

				warnings = "\n".join(
					w
					for w in (
						*scoping_warnings(tasks, config, source),
						*unresolved_dispatch_warnings(tasks, commands),
						*unsatisfiable_declaration_warnings(tasks),
						*naming_warnings,
						*placeholder_warnings(commands),
						*pep723_run_cli_warning(source),
					)
					if w
				)
				if warnings:
					print(warnings, file=sys.stderr)
				sys.exit(run_typecheck_only(source))

			if args.effects == "":
				print_available_effects(
					scope_effects,
					default_effect_names(
						effective_config, github=in_github, line_output=line_output
					),
				)
				sys.exit(0)

			if command is not None:
				if isinstance(split, HookArgv):
					refuse_command(args.expression)
				run_command_cli(
					command,
					args,
					extras,
					split.passthrough,
					parser=parser,
					axes=augmented_axes,
					base=source.parent if source is not None else None,
				)

			resolved: TaskNode
			if args.expression is None:
				if default_node is None:
					parser.print_help()
					sys.stdout.flush()
					print(
						f"{parser.prog}: error: task or expression is required "
						"(define a Config with default_task to set a default)",
						file=sys.stderr,
					)
					sys.exit(2)
				resolved = default_node
			else:
				resolved = dispatch_arg(args.expression, tasks, commands)

			overrides: dict[str, tuple[str, ...]] = {}
			for raw in args.matrix:
				try:
					k, v = parse_matrix_kv(raw)
				except ValueError as e:
					print(f"error: {e}", file=sys.stderr)
					sys.exit(2)
				overrides[k] = v
			for axis_name in augmented_axes:
				val = getattr(args, axis_name, None)
				if val is not None:
					values = parse_axis_values(val)
					if not values:
						print(f"error: --{axis_name}: at least one value required", file=sys.stderr)
						sys.exit(2)
					overrides[axis_name] = values

			if overrides:
				try:
					resolved = override_matrix(resolved, overrides)
				except ValueError as e:
					print(f"error: {e}", file=sys.stderr)
					sys.exit(2)

			if args.github_matrix:
				try:
					print(
						emit_github_matrix(
							resolved, tasks, args.github_matrix, pretty=sys.stdout.isatty()
						)
					)
				except ValueError as e:
					print(f"error: {e}", file=sys.stderr)
					sys.exit(2)
				sys.exit(0)

			resolved = strip_agent_only_pipes(resolved)

			required_axes: Final = unfilled_required_axes(resolved)
			if required_axes:
				print(
					f"error: {format_required_axes_error(required_axes, named=args.expression in tasks)}",
					file=sys.stderr,
				)
				sys.exit(2)

			empty_variants: Final = empty_variant_labels(resolved)
			if empty_variants:
				print(f"error: {format_empty_variants_error(empty_variants)}", file=sys.stderr)
				sys.exit(2)

			passthrough: Final = () if isinstance(split, HookArgv) else split.passthrough
			hook_paths: Final = (*extras, *split.paths) if isinstance(split, HookArgv) else ()
			cli_expanded: Final = expand_matrix(resolved)
			cli_requested: Final[tuple[str, ...]] = (*(args.paths or ()), *hook_paths)
			try:
				cli_changed: Final = to_changed(
					cli_requested,
					source.parent if source is not None else Path.cwd(),
					start=Path.cwd(),
				)
			except ValueError as e:
				print(
					f"error: {'camas hook' if isinstance(split, HookArgv) else '--paths'}: {e}",
					file=sys.stderr,
				)
				sys.exit(2)
			try:
				effects = resolve_effects(
					args.effects,
					effective_config,
					github=in_github,
					line_output=line_output,
					scope_effects=scope_effects,
					base=source.parent if source is not None else None,
				)
			except ValueError as e:
				print(f"error: --effects: {e}", file=sys.stderr)
				sys.exit(2)

			if cli_changed is None:
				print(coverage_message(cli_requested))
				sys.exit(0)

			if args.under is not None:
				try:
					budget_jobs: Final = resolve_jobs(args.jobs)
				except ValueError as e:
					print(f"error: {e}", file=sys.stderr)
					sys.exit(2)
				sys.exit(
					run_under(
						cli_expanded,
						args.under,
						changed=cli_changed,
						camas_dir=camas_dir,
						effects=effects,
						jobs=budget_jobs,
						dry_run=args.dry_run,
						passthrough=passthrough,
						base=source.parent if source is not None else None,
						leaf_color=effective_config.leaf_color,
					)
				)

			cli_observed: Final = timings.observed(camas_dir, cli_expanded, cli_changed)
			effects = keyed_to_run(effects, cli_observed)

			if cli_observed.node is None:
				print(coverage_message(cli_changed))
				sys.exit(0)
			resolved = cli_observed.node

			try:
				task: Final = apply_passthrough(resolved, passthrough) if passthrough else resolved
			except ValueError as e:
				print(f"error: {e}", file=sys.stderr)
				sys.exit(2)
			if args.dry_run:
				print_tree(with_default_paths(task), show_cmd=True)
				sys.exit(0)
			try:
				jobs: Final = resolve_jobs(args.jobs)
			except ValueError as e:
				print(f"error: {e}", file=sys.stderr)
				sys.exit(2)
			sys.exit(
				finish_run(
					asyncio.run(
						run(
							task,
							effects=effects,
							jobs=jobs,
							base=source.parent if source is not None else None,
							leaf_color=effective_config.leaf_color,
							identities=cli_observed.identities,
						)
					)
				)
			)

		case _:
			assert_never(state)


def _load_py(path: Path) -> TasksState:
	return load_py_tasks_state(path)


def resolve_tasks_source(
	argv: list[str], start: Path | None = None
) -> tuple[TasksState, list[str]]:
	if argv and argv[0].endswith(".py"):
		path = Path(argv[0])
		if not path.is_file():
			print(f"error: {path}: no such file", file=sys.stderr)
			sys.exit(2)
		return _load_py(path), argv[1:]

	for candidate in search_path(Path.cwd() if start is None else start):
		tasks_py = candidate / "tasks.py"
		if tasks_py.is_file():
			return _load_py(tasks_py), argv
		pyproject = candidate / "pyproject.toml"
		if pyproject.is_file():
			try:
				loaded = load_tasks(pyproject)
			except ValueError as e:
				print(f"error: {pyproject}: {e}", file=sys.stderr)
				sys.exit(2)
			if loaded.tasks:
				return loaded, argv

	return EMPTY_STATE, argv
