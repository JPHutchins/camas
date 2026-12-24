# /// script
# requires-python = ">=3.10"
# dependencies = ["camas[mcp]"]
# ///
"""Project tasks — run with `camas`. Kitchen-sink edition: every Task / Sequential /
Parallel / Config option, worked and explained, in one file — scaffolded by
`camas --init --verbose` (the MCP `camas_init` defaults to this template; the plain
`camas --init` writes the short one instead).

Read this top to bottom once, then delete everything you don't need — it is a reference,
not a project skeleton. Every command below is a cross-platform placeholder
(`python -c ...`); replace them with your real ones, same as the short starter:

	lint = Task("ruff check .")
	test = Task("cargo test", cwd=Path("rust"))
	build = Task("npm run build")

The `# /// script` block above is optional PEP 723 inline metadata; see the short
starter's docstring (`camas --init`, no `--verbose`) for what it buys you. Both it and
the `__main__` block at the bottom are inert under plain `camas`; delete them if you
don't want the standalone path.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Final

from camas import (
	AgentFormat,
	Claude,
	Clean,
	Command,
	Config,
	Effect,
	Parallel,
	Param,
	Pipe,
	Sequential,
	Task,
	by_glob,
	by_suffix,
	run_cli,
)
from camas.v0.task_event import CompletedEvent

if TYPE_CHECKING:
	from collections.abc import Sequence

	from camas.v0.leaf_state import LeafState
	from camas.v0.task import TaskNode
	from camas.v0.task_event import TaskEvent

# A leaf is any shell command, shlex-split (so quote the -c payload); the tuple form skips
# shlex entirely, which is why it's the safer choice once a command's own quoting gets hairy.
hello = Task("python -c \"print('hello from the kitchen-sink starter')\"")

# name= on a *top-level* binding does not change how you dispatch it — that's always the
# Python variable (`camas compile_step` below, never `camas compile`) — it only relabels the
# task in --list, --tree, and while it runs. Use it to give a verbose binding a short display
# name, or (further down) to name a *nested*, anonymous group, which has no binding of its own.
compile_step = Task(("python", "-c", "print('quoting-safe via the tuple form')"), name="compile")

# help= overrides the one-line summary `camas --list` and `camas <task> --help` print for a
# task, in place of the raw command — rarely needed (the command usually speaks for itself),
# but handy for a cryptic one.
documented = Task(
	"python -c \"print('see --list / <task> --help for this summary instead of the command')\"",
	help="One-line summary shown by --list and <task> --help",
)

# when= scopes a leaf whose command can't take {paths} (a compiler, `nix flake check`, ...):
# a directory-prefix string, a Path (coerced to its POSIX prefix), or a tuple of prefixes,
# OR'd together. It only ever prunes on a *scoped* run (camas <task> --paths ...) — a full run
# (plain `camas`, as below) never consults it, so both of these always execute here.
native = Task("python -c \"print('native build')\"", when=("src", "include"))
flake = Task("python -c \"print('flake check')\"", when="flake.nix")


def touches_docs(changed: tuple[str, ...]) -> bool:
	"""A `when=` callable — the general form behind the prefix-string/tuple shorthand above:
	receives the changed set (never called for a full run) and decides whether this leaf
	applies.
	"""
	return any(c.startswith("docs/") for c in changed)


docs_build = Task("python -c \"print('build docs')\"", name="docs", when=touches_docs)


def web_paths(changed: tuple[str, ...]) -> tuple[str, ...]:
	"""A hand-written `paths=` callable — the shape `by_suffix` builds for you below: map
	the changed set to the args {paths} injects, and return a default target — never () —
	when `changed` is empty (a full run), so a formatter reading stdin on no args never
	hangs.
	"""
	return tuple(c for c in changed if c.endswith((".ts", ".tsx"))) if changed else ("web",)


# mutates=True marks a leaf that writes the workspace (a formatter, an auto-fixer). It has two
# jobs: `camas --under=<duration>` serializes mutating subtrees ahead of a Parallel's pure
# read-only siblings, so a mutator never runs concurrently with a checker over the same files;
# and it's the natural node to register as Config(agent=Claude(fix=...)) below. paths= plus
# the {paths} token in the command is what makes it narrowable: `camas fmt --paths a.py` rewrites
# the command to touch only a.py; with no --paths (a full run) {paths} becomes ".".
# A fixer that takes files of any type says so with by_glob(("**/*",)).
fmt = Task('python -c "" {paths}', mutates=True, paths=by_suffix((".py", ".pyi")))

# Clean(mutator=..., check=..., before=...) is the committed-generated-code drift gate: it runs
# the mutating generator between two runs of the check command — clean-before first (a tree
# dirty to start fails there and skips the generator), clean-after last (its failure's output is
# the drift diagnostic). check= defaults to GIT_PORCELAIN() — a factory, so importing it
# registers no runnable task — and before=False drops the pre-check. The mutator= task must be
# marked mutates=True; Clean raises otherwise. The placeholders below are inert (nothing writes,
# the check always passes); a real gate pairs a generator that writes with the default check.
# Under --under budget mode the gate keeps its ordering (#306); a check leaf measured over
# budget is excluded outright, and a mutator measured over budget drops like any leaf,
# leaving the checks to run around an un-run generator, so drift goes undetected. A pipe
# kept whole for an untimed sibling runs its over-budget stages too, and a suffix-only cut
# keeps the surviving prefix.
generators = Clean(
	mutator=Task("python -c \"print('generated')\"", mutates=True),
	check=Task("python -c pass"),
)

# Pipe(*stages, agent_only=False) wires each stage's stdout into the next stage's stdin — no
# shell, so every stage stays its own argv vector and {paths} substitution never re-parses
# through a shell quoting layer. Stages must be leaves. The pipeline fails pipefail-style: any
# stage's non-zero exit fails the run, so a producer failing under a succeeding last stage is
# still a failure, and every stage still runs to completion (a dying stage feeds EOF downstream).
# agent_only=True runs the full pipeline only on agent runs (camas_run, camas_gate, camas mcp gate)
# and collapses to the first stage alone on every other run (the CLI, the fix, a Command) — agent
# runs get the piped structured output, every other run the plain human-readable output, the same
# split as agent_format's args. Stages also compose with `>`:
# clippy > "sarif" is a Pipe — parenthesize a chain of more than two ((a > b) > c), since Python
# chains `>` comparisons. The placeholders below are inert (nothing writes); a real pipeline
# pairs a producer with the converter that turns its output into the agent's structured format.
diagnostics = Pipe(
	Task("python -c \"print('hello')\""),
	Task("python -c pass"),
	agent_only=True,
)

# Command(*tasks) is a side-effectful action or interactive program: on the CLI it runs attached
# to the terminal, as if typed; over MCP, camas_command runs it. It never composes into a task.
# Its tasks run in sequence. Each Param in params= fills {name} with one typed value: by
# position or flag on the CLI (camas greet_interactively --greeting=hey), by name over MCP.
greet_interactively = Command(
	Task("python -c \"input('name? ')\""),
	("python", "-c", "import sys; print(sys.argv[1])", "{greeting}"),
	params={"greeting": Param(str, default="hello", help="what to say after the prompt")},
)

# by_suffix(suffixes, default=...) builds a paths= callable: it filters the changed files by
# extension on a scoped run, and returns default on a full run (never empty, for the reason
# above). A command with no {paths} token can't be narrowed at all — its paths= is then a
# no-op and it always runs, which is why paths= always pairs with a {paths} placeholder.
lint = Task('python -c "" {paths}', paths=by_suffix((".py", ".pyi"), default=(".",)))

# by_glob(patterns, default=...) is by_suffix's prefix-aware sibling: it keeps the changed files
# matching any shell-glob pattern (** spans any directory depth, * stays within a segment), so a
# pre-commit files: filter that is a directory prefix plus a suffix ports to one scope instead of
# a hand-written callable.
typed_lint = Task(
	'python -c "" {paths}', paths=by_glob(("src/**/*.py", "src/**/*.pyi"), default=("src",))
)

# The hand-written callable from above, wired to a leaf the same way.
web_lint = Task('python -c "" {paths}', paths=web_paths)

# agent_format=AgentFormat(args, kind) is for agent runs (camas_run, camas_gate, camas mcp gate):
# they append args to the command and tag the resulting diagnostics as kind; every other run leaves
# the command untouched. kind is one of the standards that agents read: sarif, rdjson, lsp, junit,
# tap, or raw (the default when agent_format is unset). The tuple shorthand
# agent_format=("--output-format sarif", "sarif") coerces to the same thing. limit= (default
# 8000) caps a structured payload in characters — over it, a sarif or junit report becomes a short
# list of its failures, and any other kind a pointer to the full file/log, instead of a truncated
# (and invalid) document; raw from stdout is exempt. A tool that writes its diagnostics to a file
# rather than stdout (pytest --junitxml, pytest-json-report) puts the literal {report} in args
# instead — agent_format=("--junitxml {report}", "junit") — and camas substitutes an allocated path,
# then reads that file for the payload.
checked = Task(
	"python -c \"print('checked')\"",
	agent_format=AgentFormat("--output-format sarif", "sarif", limit=4_000),
)

# cwd runs the leaf from that directory (accepts a bare str too, e.g. cwd="rust"); Path() —
# the current directory — is used here only to keep this file's own placeholders working with
# no real subproject around. A leaf with a cwd in the project but no when= falls back to gating on
# that directory when scoped (the monorepo default); set when="." to opt back into always-run.
subproject = Task("python -c \"print('subproject build')\"", cwd=Path())

# matrix= clones the subtree per axis value, interpolating {NAME} into cmd/env/cwd; env= is
# scoped to the subtree. Pin an axis from the CLI: camas greet --NAME Grace
greet = Parallel(
	Task("python -c \"import os; print(os.environ['GREETING'] + ', {NAME}!')\""),
	matrix={"NAME": ("Ada", "Grace")},
	env={"GREETING": "hello"},
	help="say hello to everyone at once",
)

# A second axis multiplies the cross-product; override either (or both) from the CLI with a
# comma-separated list: camas meet --NAME1 Clara,Dolores
meet = Parallel(
	Task("python -c \"print('hi {NAME1}, meet {NAME2}')\""),
	matrix={"NAME1": ("Jane", "Ada"), "NAME2": ("Wendy", "Alyssa")},
	help="cross a two-axis matrix",
)

# variants= is the coupled form of matrix=: a tuple of bundles whose values only make sense
# together (a target with its runner), so it fans out over the listed bundles rather than a
# cross-product. It composes with matrix= on the same node — the run-set is the axes crossed
# with the variants — and every variant must bind the same keys. Pinning a variants key from
# the CLI filters to the bundles that bind it: camas port --TARGET wasm
port = Parallel(
	Task("python -c \"print('build {TARGET} with {TOOLCHAIN} ({PROFILE})')\""),
	variants=(
		{"TARGET": "wasm", "TOOLCHAIN": "emscripten"},
		{"TARGET": "native", "TOOLCHAIN": "clang"},
	),
	matrix={"PROFILE": ("debug", "release")},
	help="two coupled targets × two profiles = four cells, not eight",
)

# cwd=/env=/paths=/when= set on a Sequential or Parallel — not just a Task — are the default
# for any descendant leaf that sets none of its own, the same propagation as matrix= above.
# Sequential runs its children in order, short-circuiting on the first failure; Parallel runs
# them concurrently (wall-clock max, not sum) — reach for Sequential only for real ordering (a
# mutating step, or one that consumes a prior's output), never to fake an independent-work "&&"
# chain.
frontend = Sequential(
	Task('python -c "" {paths}', mutates=True),
	Task('python -c "" {paths}'),
	cwd=Path(),
	env={"NODE_ENV": "production"},
	paths=by_suffix((".ts", ".tsx")),
	help="cwd=/env=/paths= here are inherited by both children, which set none of their own",
)

# The operators build the same groups without the constructors: `+` chains into a Sequential and
# `|` gathers into a Parallel (`+` binds tighter than `|`, so parenthesize), and `-` removes a
# direct child (raising if it isn't one). A left operand with fields of its own (frontend's
# cwd=/env= above) or of another group kind nests whole instead of being extended, so an operator
# never moves a task into or out of a field's scope: quick is Sequential(Parallel(lint,
# typed_lint), checked).
quick = (lint | typed_lint) + checked
narrow = quick - checked


def python_versions_from(version_file: Path) -> tuple[str, ...]:
	"""An authoring idiom the engine can't enforce, straight from camas's own `tasks.py`:
	source a matrix axis from your project's single source of truth instead of hardcoding a
	list that drifts out from under it. This one reads a `.python-version` file — the same
	recipe reads a `rust-toolchain.toml`, an `.nvmrc`, whatever your project's SSOT is;
	`tasks.py` is real Python, so read it. The missing-file fallback exists only so this
	template keeps loading in a brand-new project; a real project usually deletes it and lets
	a missing SSOT raise.
	"""
	if not version_file.exists():
		return ("3.13",)
	return tuple(
		stripped
		for line in version_file.read_text(encoding="utf-8").splitlines()
		if (stripped := line.strip()) and not stripped.startswith("#")
	)


PY_VERSIONS: Final = python_versions_from(Path(__file__).parent / ".python-version")

versions = Parallel(
	Task("python -c \"print('checked on {PY}')\""),
	matrix={"PY": PY_VERSIONS},
	help="axis sourced from this project's own .python-version — see python_versions_from",
)


class Announce(Effect[None]):
	"""A custom output renderer, discovered automatically from this file: `camas --effects`
	lists it beside the built-ins and `camas --effects='(Announce(),)'` activates it. These
	three methods are the whole Effect protocol; the generic parameter is a per-leaf context
	this stateless example doesn't need (`None`). Import the event/state types from the
	versioned namespace (`camas.v0.…`, at the top) to pin the API generation your plugin is
	written against.
	"""

	async def setup(self, task: TaskNode) -> None: ...

	async def on_event(self, event: TaskEvent, states: Sequence[LeafState], ctx: None) -> None:
		if isinstance(event, CompletedEvent):
			print(f"announce: {event.task.name or event.task.cmd} is done")

	async def teardown(self, ctxs: tuple[None, ...]) -> None: ...


# Monorepos: Project("libs") — imported from camas like everything above, not demonstrated
# live here since it needs a real child directory to resolve — binds another tasks.py by path
# (relative to this file) as a single task node, mounted under the binding's name (camas libs,
# camas libs.search.lint, ...). A reference composes the child's *matching* Config field: the
# same libs in default_task grabs the child's default_task, in agent.fix its fix node, and so
# on.
#
# The CLI (and [tool.camas.tasks] in pyproject.toml, camas's TOML authoring surface) also
# accepts typed expressions that reference this file's own bindings by bare name — e.g.
# `camas '{lint, checked}'` or `camas 'Parallel(lint, checked)'` — resolved the same way a
# monorepo's dotted names are.
ci = Sequential(
	hello,
	Parallel(compile_step, documented, native, flake, docs_build, "python --version"),
	Parallel(greet, meet, versions, port),
	frontend,
	# name= on a *nested*, anonymous group (no binding of its own) is the other half of the
	# lesson at the top: it has no dispatch key at all, only this display label.
	Sequential(fmt, lint, typed_lint, web_lint, checked, subproject, name="checks"),
)

# Config is discovered by type, under any binding name (here `_`): bare `camas` runs
# default_task, or github_task under GitHub Actions (falling back to default_task when unset).
# default_effects/default_github_effects override the engine's chosen renderer per environment
# — e.g. default_effects=(Announce(),) would make the plugin above the default; None (shown
# here) defers to the engine, an explicit () would mean no effects at all. camas_dir relocates
# the .camas/ run-log and timing-cache directory (default shown here); delete that directory
# any time to reset the cache.
#
# leaf_color=True (the default, shown here) forces color on in every leaf's environment, so a
# tool that would drop color into camas's pipe still colors the tree and an ANSI-rendering CI
# log. Set it False when a leaf's output is data instead of display — a test asserting on a
# tool's plain text — because the forcing env is inherited by whatever the leaf spawns too.
# One leaf opts out on its own with env={"NO_COLOR": "1"}, which wins either way.
#
# agent= takes an Agent — today that union is just Claude, wiring the Claude Code plugin: fix
# is the registered fix node (fmt, above) that camas_gate and the turn-end Stop hook run;
# check is what the gate validates (None would defer to default_task/github_task, scoped by
# --paths and time-boxed by --under);
# default is what a no-task `camas_run` runs (None would defer to check, then
# github_task/default_task).
# Bind the CI-only extension to a name so camas_list reports it as the github default; an
# anonymous inline composite in a Config task field would surface as null (camas --check flags it).
github_ci = Sequential(ci, "python -c \"print('extra check only under GitHub Actions')\"")

_ = Config(
	default_task=ci,
	github_task=github_ci,
	default_effects=None,
	default_github_effects=None,
	camas_dir=".camas",
	leaf_color=True,
	agent=Claude(fix=fmt, check=ci, default=hello),
)

# The PEP 723 standalone flow (see the module docstring): running this file directly
# (`uv run tasks.py <task>`) dispatches through camas. Inert when the `camas` command
# discovers this file itself.
if __name__ == "__main__":
	run_cli(globals())
