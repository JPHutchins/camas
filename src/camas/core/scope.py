# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import shlex
import sys
from itertools import chain
from pathlib import PurePosixPath
from typing import TYPE_CHECKING, Final, Literal, NamedTuple, cast

if sys.version_info >= (3, 11):
	from typing import assert_never
else:  # pragma: no cover
	from typing_extensions import assert_never

from ..v0.task import Group, Pipe, Task, rebuilt
from .changed import Deleted, Folder, folders_narrowed_to, label_of, names_of, path_of, within
from .folder_scope import (
	as_in_a_full_run,
	files_in_scope,
	in_the_project,
	narrowed_where_kept,
	outermost,
)
from .task import task_label
from .traversal import flatten_leaves

if TYPE_CHECKING:
	from collections.abc import Callable, Iterable
	from pathlib import Path

	from ..v0.task import PathScope, TaskNode, WhenPredicate
	from .changed import ChangedPath


PATHS_TOKEN: Final = "{paths}"


def coverage_message(paths: Iterable[ChangedPath]) -> str:
	"""
	>>> coverage_message(("docs/x.md", "README.md"))
	'No task leaf covers docs/x.md, README.md — nothing to run.'
	>>> coverage_message(("",))
	'No task leaf covers (no paths given) — nothing to run.'
	>>> coverage_message((Deleted("gone.py"),))
	'No task leaf covers gone.py (deleted) — nothing to run.'
	"""
	return f"No task leaf covers {', '.join(map(label_of, paths)) or '(no paths given)'} — nothing to run."


def _when_matches(
	when: str | tuple[str, ...] | WhenPredicate, changed: tuple[ChangedPath, ...]
) -> bool:
	"""
	>>> _when_matches("src", ("src/a.py",)), _when_matches("src", ("docs/x.md",))
	(True, False)
	>>> _when_matches(("src", "include"), ("include/h.h",))
	True
	>>> _when_matches(lambda c: "x" in c, (Deleted("x"),))
	True
	>>> _when_matches("web/app", (Folder("web", ()),))
	True
	>>> _when_matches(lambda c: "web/x" in c, (Folder("web", ("web/x",)),))
	True
	>>> _when_matches(lambda c: True, (Folder("empty", ()),))
	False
	"""
	match when:
		case str():
			return any(_touches(c, when) for c in changed)
		case tuple():
			return any(  # pyright: ignore[reportUnknownArgumentType, reportUnknownVariableType]
				_touches(c, prefix)  # ty: ignore[invalid-argument-type]
				for c in changed
				for prefix in when
			)
		case _:
			names: Final = names_of(changed)
			return bool(names) and when(names)


def _touches(changed: ChangedPath, prefix: str) -> bool:
	return within(path_of(changed), prefix) or (
		isinstance(changed, Folder) and within(prefix, changed.path)
	)


def _parts(
	paths: str | PathScope, changed: tuple[ChangedPath, ...], cwd: Path | None = None
) -> tuple[str, ...]:
	"""
	>>> _parts(".", ())
	('.',)
	>>> _parts("src", ("src/app.py", "docs/readme.md", Deleted("src/gone.py")))
	('src/app.py',)
	>>> _parts("web/app", (Folder("web", ()),)), _parts("web", (Folder("web/app", ()),))
	(('web/app',), ('web/app',))
	>>> _parts("web/app", ("web/app/a", "web/b", Folder("web", ("web/app/a", "web/b"))))
	('web/app',)
	>>> _parts("./web/app/", ("web/app/a", Folder("web", ("web/app/a",))))
	('web/app',)
	>>> _parts(".", (Folder("web/app", ()), "a", Folder("web", ())))
	('a', 'web')
	>>> python = lambda c: tuple(p for p in c if p.endswith(".py")) if c else (".",)
	>>> _parts(python, ("a.py", "b.rs", Deleted("gone.py"))), _parts(python, (Deleted("gone.py"),))
	(('a.py',), ())
	>>> _parts(lambda c: ("tests",), (Deleted("src/gone.py"),))
	('tests',)
	"""
	if not isinstance(paths, str):
		return as_in_a_full_run(paths, changed, cwd)
	if not changed:
		return (paths,)
	scope: Final = PurePosixPath(paths).as_posix()
	touched: Final = tuple(
		(path_of(c) if within(path_of(c), scope) else scope, isinstance(c, Folder))
		for c in changed
		if not isinstance(c, Deleted) and _touches(c, scope)
	)
	return outermost(
		(part for part, _ in touched),
		frozenset(part for part, is_folder in touched if is_folder),
		changed,
	)


def _inject(cmd: str | tuple[str, ...], parts: tuple[str, ...]) -> str | tuple[str, ...]:
	"""
	>>> _inject("ruff format {paths}", ("a.py", "b.py"))
	'ruff format a.py b.py'
	>>> _inject(("ruff", "format", "{paths}"), ("a.py", "b.py"))
	('ruff', 'format', 'a.py', 'b.py')
	>>> _inject("ruff format {paths}", ())
	'ruff format'
	"""
	match cmd:
		case str():
			if not parts:
				return cmd.replace(" " + PATHS_TOKEN, "").replace(PATHS_TOKEN, "")
			return cmd.replace(PATHS_TOKEN, shlex.join(parts))
		case tuple():
			return tuple(p for tok in cmd for p in (parts if tok == PATHS_TOKEN else (tok,)))
		case _:
			assert_never(cmd)


def _rebase_to_cwd(parts: tuple[str, ...], cwd: Path | None) -> tuple[str, ...]:
	"""
	>>> from pathlib import Path
	>>> _rebase_to_cwd(("src-tauri/src/main.rs", "outside/x"), Path("src-tauri"))
	('src/main.rs', 'outside/x')
	>>> _rebase_to_cwd(("a.py",), None)
	('a.py',)
	"""
	if cwd is None:
		return parts
	root = PurePosixPath(cwd.as_posix())
	return tuple(
		PurePosixPath(p).relative_to(root).as_posix()
		if PurePosixPath(p).is_relative_to(root)
		else p
		for p in parts
	)


def _as_operands(
	rebased: tuple[str, ...], parts: tuple[str, ...], changed: tuple[ChangedPath, ...]
) -> tuple[str, ...]:
	"""
	>>> _as_operands(("--files", "-a.py", "b.py"), ("--files", "sub/-a.py", "b.py"), ("sub/-a.py",))
	('--files', './-a.py', 'b.py')
	"""
	named: Final = (
		frozenset((*map(path_of, changed), *names_of(changed)))
		if any(path.startswith("-") for path in rebased)
		else frozenset[str]()
	)
	return tuple(
		f"./{path}" if path.startswith("-") and part in named else path
		for path, part in zip(rebased, parts, strict=True)
	)


def _cwd_around_the_scope(task: Task) -> Path | None:
	"""
	>>> from pathlib import Path
	>>> _cwd_around_the_scope(Task("t {paths}", cwd="web", paths=".")) == Path("web")
	True
	>>> _cwd_around_the_scope(Task("t {paths}", cwd="tools", paths="src")) is None
	True
	"""
	return (
		None
		if task.cwd is not None
		and isinstance(task.paths, str)
		and not within(task.paths, task.cwd.as_posix())
		and not within(task.cwd.as_posix(), task.paths)
		else task.cwd
	)


def _reachable(task: Task, changed: tuple[ChangedPath, ...]) -> tuple[ChangedPath, ...]:
	return (
		folders_narrowed_to(_cwd_around_the_scope(task), changed)
		if task.cwd is None
		or task.paths is None
		or isinstance(task.paths, str)
		or task.when in (None, task.cwd.as_posix())
		else narrowed_where_kept(task.paths, task.cwd, changed)
	)


def files_kept(task: Task, changed: tuple[ChangedPath, ...]) -> frozenset[str]:
	return files_in_scope(
		task.paths if task.paths is not None else ".",
		_reachable(in_the_project(task, changed), changed),
	)


def _resolve_leaf(task: Task, changed: tuple[ChangedPath, ...]) -> Task | None:
	posix = tuple(c.replace("\\", "/") if isinstance(c, str) else c for c in changed)
	located: Final = in_the_project(task, posix)
	if posix and located.when is not None and not _when_matches(located.when, posix):
		return None
	if not takes_paths(task):
		return task
	reachable: Final = _reachable(located, posix)
	parts = (
		_parts(task.paths if task.paths is not None else ".", reachable, located.cwd)
		if reachable or not changed
		else ()
	)
	if changed and not parts:
		return None
	return Task(
		cmd=_inject(
			task.cmd,
			_as_operands(
				_rebase_to_cwd(parts, located.cwd),
				parts,
				reachable,
			),
		),
		name=task.name,
		env=task.env,
		cwd=task.cwd,
		help=task.help,
		mutates=task.mutates,
		paths=task.paths,
		when=task.when,
		agent_format=task.agent_format,
	)


def scope_to_changed(node: TaskNode, changed: tuple[ChangedPath, ...]) -> TaskNode | None:
	"""
	>>> from camas.v0.task import Parallel
	>>> py = Task("ruff check {paths}", name="lint", paths=".")
	>>> scope_to_changed(py, ("src/app.py",)).cmd
	'ruff check src/app.py'
	>>> scope_to_changed(Task("cargo check", name="cargo"), ("src/app.py",)).cmd
	'cargo check'
	>>> scope_to_changed(Parallel(py), ("README.md",)) == Parallel(Task("ruff check README.md", name="lint", paths="."))
	True
	>>> scope_to_changed(Parallel(Task("ruff {paths}", paths="src")), ("docs/x.md",)) is None
	True
	>>> scope_to_changed(Task("cargo check", name="cargo", when="src"), ("docs/x.md",)) is None
	True
	>>> scope_to_changed(Task("cargo check", name="cargo", when="src"), ("src/a.rs",))
	Task(cmd='cargo check', name='cargo', env={}, cwd=None, when='src')
	"""
	return scoped_walk(node, changed).node


def _suffix_only_prune(pruned: tuple[int, ...], kept: int, total: int) -> bool:
	return pruned == tuple(range(kept, total))


def only_scoped(node: TaskNode) -> TaskNode | None:
	"""
	>>> only_scoped(Task("ruff --fix {paths}") + Task("make generate")).tasks
	(Task(cmd='ruff --fix {paths}', name=None, env={}, cwd=None),)
	>>> only_scoped(Task("make generate")) is None
	True
	"""
	match node:
		case Task():
			return node if takes_paths(node) else None
		case Pipe(tasks=stages):
			return node if writes_only_to_paths(cast("tuple[Task, ...]", stages)) else None
		case Group() as group:
			scoped: Final = tuple(
				child for task in group.tasks if (child := only_scoped(task)) is not None
			)
			return rebuilt(group, *scoped) if scoped else None
		case _:
			assert_never(node)


def writes_only_to_paths(stages: tuple[Task, ...]) -> bool:
	"""
	>>> writes_only_to_paths((Task("cat names"), Task("ruff --fix {paths}", mutates=True)))
	True
	>>> writes_only_to_paths((Task("make generate", mutates=True), Task("ruff --fix {paths}")))
	False
	>>> writes_only_to_paths((Task("cat names"),))
	False
	"""
	return any(map(takes_paths, stages)) and not any(
		stage.mutates and not takes_paths(stage) for stage in stages
	)


def takes_paths(task: Task) -> bool:
	"""
	>>> takes_paths(Task("ruff {paths}")), takes_paths(Task(("ruff", "{paths}")))
	(True, True)
	>>> takes_paths(Task("ruff ."))
	False
	"""
	return PATHS_TOKEN in task.cmd


class Pruned(NamedTuple):
	node: TaskNode | None
	pipe_cut: tuple[Task, ...]


def prune_pipes(
	node: TaskNode,
	keep_stage: Callable[[Task], Task | None],
	keep_whole_pipe: Callable[[tuple[Task, ...]], bool] | None = None,
) -> Pruned:
	match node:
		case Task():
			return Pruned(keep_stage(node), ())
		case Pipe(tasks=stages):
			stage_tasks: Final = cast("tuple[Task, ...]", stages)
			if keep_whole_pipe is not None and keep_whole_pipe(stage_tasks):
				return Pruned(node, ())
			mapped = tuple(keep_stage(t) for t in stage_tasks)
			kept = tuple(stage for stage in mapped if stage is not None)
			pruned_indices = tuple(i for i, stage in enumerate(mapped) if stage is None)
			if kept and _suffix_only_prune(pruned_indices, len(kept), len(stage_tasks)):
				return Pruned(rebuilt(node, *kept), ())
			return Pruned(
				None,
				tuple(t for t, stage in zip(stage_tasks, mapped, strict=True) if stage is not None),
			)
		case Group() as group:
			pruned_children = tuple(
				prune_pipes(c, keep_stage, keep_whole_pipe) for c in group.tasks
			)
			survivors = tuple(child.node for child in pruned_children if child.node is not None)
			return Pruned(
				rebuilt(group, *survivors) if survivors else None,
				tuple(chain.from_iterable(child.pipe_cut for child in pruned_children)),
			)
		case _:
			assert_never(node)


def with_default_paths(node: TaskNode) -> TaskNode:
	"""
	>>> with_default_paths(Task("ruff format {paths}", paths="."))
	Task(cmd='ruff format .', name=None, env={}, cwd=None, paths='.')
	>>> with_default_paths(Task("mypy ."))
	Task(cmd='mypy .', name=None, env={}, cwd=None)
	"""
	return scope_to_changed(node, ()) or node


class Scoped(NamedTuple):
	node: TaskNode | None
	pairs: tuple[tuple[Task, Task], ...]
	pipe_cut: tuple[Task, ...]


def scoped_walk(node: TaskNode, changed: tuple[ChangedPath, ...]) -> Scoped:
	original_and_clone_by_clone_id: dict[int, tuple[Task, Task]] = {}

	def resolve_stage(task: Task) -> Task | None:
		scoped = _resolve_leaf(task, changed)
		if scoped is not None:
			original_and_clone_by_clone_id[id(scoped)] = (task, scoped)
		return scoped

	pruned = prune_pipes(node, resolve_stage)
	pairs = (
		tuple(original_and_clone_by_clone_id[id(info.task)] for info in flatten_leaves(pruned.node))
		if pruned.node is not None
		else ()
	)
	return Scoped(pruned.node, pairs, pruned.pipe_cut)


def scoped_leaves(
	node: TaskNode, changed: tuple[ChangedPath, ...]
) -> tuple[tuple[Task, Task], ...]:
	"""
	>>> [(a.cmd, b.cmd) for a, b in scoped_leaves(Task("pylint {paths}", paths="."), ("a.py",))]
	[('pylint {paths}', 'pylint a.py')]
	>>> scoped_leaves(Task("pylint {paths}", paths="src"), ("docs/x.md",))
	()
	"""
	return scoped_walk(node, changed).pairs


def resolve_default_leaf(task: Task) -> Task:
	"""
	>>> resolve_default_leaf(Task("ruff check {paths}", paths=".")).cmd
	'ruff check .'
	>>> resolve_default_leaf(Task("mypy .")).cmd
	'mypy .'
	"""
	return _resolve_leaf(task, ()) or task


class ScopeWarning(NamedTuple):
	kind: Literal["inert_paths", "empty_full_run_callable", "raising_full_run_callable"]
	task: str
	message: str


def scope_warnings(node: TaskNode) -> tuple[ScopeWarning, ...]:
	"""
	>>> from camas.v0.task import Parallel, by_suffix
	>>> scope_warnings(Task("cargo build", name="cargo", paths="."))[0].kind
	'inert_paths'
	>>> scope_warnings(Parallel(Task("cargo build", name="cargo"), paths="."))
	()
	>>> scope_warnings(Task("ruff check {paths}", name="lint", paths=lambda c: c))[0].kind
	'empty_full_run_callable'
	>>> scope_warnings(Task("ruff check {paths}", name="lint", paths=by_suffix((".py",))))
	()
	"""
	match node:
		case Task() as task:
			label = task_label(task)
			inert = (
				(
					ScopeWarning(
						"inert_paths",
						label,
						f"task {label!r} sets paths= but its command has no {PATHS_TOKEN} "
						f"token, so it is never narrowed or pruned; add {PATHS_TOKEN} to the "
						"command, or use when= to gate it on the changed set",
					),
				)
				if task.paths is not None and PATHS_TOKEN not in task.cmd
				else ()
			)
			full_run = (
				_full_run_warnings(label, task.paths)
				if PATHS_TOKEN in task.cmd
				and task.paths is not None
				and not isinstance(task.paths, str)
				else ()
			)
			return inert + full_run
		case Group() as group:
			return tuple(w for t in group.tasks for w in scope_warnings(t))
		case _:
			assert_never(node)


def _full_run_warnings(label: str, paths: PathScope) -> tuple[ScopeWarning, ...]:
	"""
	>>> [w.kind for w in _full_run_warnings("lint", lambda c: (c[0],))]
	['raising_full_run_callable']
	"""
	try:
		parts: Final = paths(())
	except Exception as e:
		return (
			ScopeWarning(
				"raising_full_run_callable",
				label,
				f"task {label!r}'s paths callable raises {e!r} on the empty tuple that a full run "
				"passes to it, so a full run fails; return a default for the empty change set, "
				"e.g. by_suffix(suffixes, default=...)",
			),
		)
	return (
		(
			ScopeWarning(
				"empty_full_run_callable",
				label,
				f"task {label!r}'s paths callable returns () on a full run, so its "
				f"{PATHS_TOKEN} would be stripped entirely — a tool reading stdin on no "
				"args may hang or misbehave; return a default for the empty change set, "
				"e.g. by_suffix(suffixes, default=...)",
			),
		)
		if parts == ()
		else ()
	)


def scope_warning_messages(nodes: Iterable[TaskNode]) -> tuple[str, ...]:
	"""
	>>> t = Task("cargo build", name="cargo", paths=".")
	>>> len(scope_warning_messages((t, t)))
	1
	>>> scope_warning_messages((Task("cargo build", name="cargo"),))
	()
	"""
	return tuple(
		w.message for w in dict.fromkeys(w for node in nodes for w in scope_warnings(node))
	)
