# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

"""Pydantic wire models for the MCP tools' JSON-RPC payloads."""

from __future__ import annotations

from typing import Annotated, Any, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictFloat, StrictInt, StrictStr

from ..core.jobs import JOBS_UNIT


class Finished(BaseModel):
	"""A leaf that ran to exit with a returncode."""

	type: Literal["finished"] = "finished"
	returncode: int
	elapsed: float
	output: list[str] = Field(default_factory=list)
	"""Filled only by `verbosity` "full", and only for a leaf that didn't fail. `camas_command` keeps
	the last lines, after a note (with any log) where it cuts, or none in a long failing answer."""


class Skipped(BaseModel):
	"""A leaf that never ran because of another leaf's outcome."""

	type: Literal["skipped"] = "skipped"
	returncode: int
	blocked_by: str | None = None


class Stopped(BaseModel):
	"""A leaf that belongs to a run or pipe that camas stopped."""

	type: Literal["stopped"] = "stopped"
	returncode: int
	elapsed: float
	output: list[str] = Field(default_factory=list)
	"""Filled only by `verbosity` "full", and only for a leaf that didn't fail. `camas_command` keeps
	the last lines, after a note (with any log) where it cuts, or none in a long failing answer."""


class Errored(BaseModel):
	"""A leaf whose command could not be spawned; it never ran."""

	type: Literal["errored"] = "errored"
	returncode: int
	message: str


class Planned(BaseModel):
	"""A leaf a `dry_run` resolved but did not execute — part of the plan a real run would
	run. Distinct from `skipped` (a leaf a real run pruned), so an all-`planned` preview
	reads as "these leaves would run", not as a green "nothing to do".
	"""

	type: Literal["planned"] = "planned"
	returncode: int = 0
	"""Always `0` — a planned leaf never ran; the field exists so a planned leaf is uniformly
	a non-failure alongside the other never-ran outcomes."""


Completion = Annotated[
	Finished | Skipped | Stopped | Errored | Planned, Field(discriminator="type")
]
"""Tagged union of run outcomes: the four mirroring `camas.v0.completion.Completion` plus the
dry-run-only `Planned` (a leaf previewed, never executed)."""


class LeafReport(BaseModel):
	"""One executed leaf, in DFS order, with its resolved command and outcome."""

	name: str
	command: str
	cwd: str | None = None
	completion: Completion
	log: str | None = None
	"""Filesystem path to this leaf's full output log, when one was written."""


class ExcludedLeaf(BaseModel):
	"""A leaf a time budget did not run — measured over its limit, dropped by a pipe cut, or
	(in `BudgetReport.running_over_budget`) run anyway to measure an untimed pipe sibling.
	"""

	name: str
	reason: Literal["over_budget", "pipe_cut", "not_covered"]
	estimated_s: float | None = None
	"""The leaf's observed estimate; null when it has never been timed."""


class BudgetReport(BaseModel):
	"""How a `camas_run` time budget (`under`) partitioned the task's leaves."""

	budget_s: float
	selected: tuple[str, ...]
	"""Leaves that run: those whose estimate fit the budget, plus any unmeasured ones, plus
	the over-budget pipe stages that run to measure untimed siblings.
	"""
	unmeasured: tuple[str, ...] = ()
	"""The selected leaves with no prior estimate — run to record one, since skipping them
	would keep them forever unmeasured.
	"""
	running_over_budget: tuple[ExcludedLeaf, ...] = ()
	"""The over-budget leaves that run anyway — a pipe kept whole for its untimed siblings —
	counted in `selected`, not `excluded`.
	"""
	dropped_by_pipe_cut: tuple[ExcludedLeaf, ...] = ()
	"""Planned leaves that do not run — a mid-pipe cut dropped the pipe they sit in."""
	not_covered: tuple[ExcludedLeaf, ...] = ()
	"""Planned leaves the changed paths pruned themselves — scope-pruned fits and untimed
	leaves, which otherwise vanish from the census."""
	excluded: tuple[ExcludedLeaf, ...]


class AgentEnvelope(BaseModel):
	"""One failure: a leaf, a whole pipe under its own name, or a failing earlier stage of a pipe.
	A pipe's envelope has the exit code of its last failing stage and the output of its last stage,
	even when that stage passed.
	"""

	name: str
	exit_code: int
	output_kind: Literal["sarif", "rdjson", "lsp", "junit", "tap", "raw"]
	"""A `sarif` or `junit` payload always parses. camas doesn't read `rdjson`, `lsp` and `tap`: such
	a payload is what the tool gave, or a sentence that points to `log`. `raw` is any other text."""
	payload: str
	truncated: bool = False
	"""True when `payload` is an excerpt, a list of what a longer report found, or a pointer to
	`log`."""
	output: str | None = None
	"""The last lines of the command's plain output: when the report in `payload` shows no failure
	or can't be read by camas, or when the command printed other text around it."""
	log: str | None = None
	"""The file with everything that `payload` came from: the tool's report, or the leaf's output."""


class RunResponse(BaseModel):
	"""Structured result of a run — camas's `RunResult`, faithfully on the wire."""

	returncode: int
	elapsed: float
	passed: int
	failed: int
	skipped: int
	planned: int = 0
	"""Leaves previewed by a `dry_run` (would run, never executed); `0` for a real run."""
	interrupt_count: int
	leaves: tuple[LeafReport, ...]
	diagnostics: tuple[AgentEnvelope, ...] | None = None
	"""The failures, in order. A failed pipe has an envelope under its own name and then one for each
	earlier stage that failed, or only the latter when its last stage never ran. Empty when nothing
	failed; null for `verbosity` "summary" and for a `dry_run`."""
	truncated: bool = False
	"""True when any envelope in `diagnostics` is, or something was cut to keep the answer small."""
	budget: BudgetReport | None = None
	"""Present when the run was time-budgeted (`camas_run` with `under`)."""


class TaskInfo(BaseModel):
	"""One task discoverable in the project, as `camas_list` reports it."""

	name: str
	help: str | None = None
	command_preview: str
	matrix_axes: dict[str, list[str]] = Field(
		default_factory=dict,
		description=(
			"Every axis a run can override, axis name -> its values: a matrix= axis (whose values "
			"an override replaces) or a variants= key (whose values an override filters to). Read "
			"`variants` before assuming a cross product."
		),
	)
	variants: list[dict[str, str]] | None = Field(
		default=None,
		description=(
			"The coupled bundles this task declares with variants=, if any — the run-set is the "
			"matrix axes crossed with these, NOT the cross product of every key in matrix_axes."
		),
	)
	is_default: bool = False
	is_github_default: bool = False
	estimated_s: float | None = None
	"""Wall-clock seconds composed from observed leaf durations, when all are known."""
	samples: int | None = None
	"""Fewest runs informing any leaf in the estimate — its confidence."""
	slowest_leaf: str | None = None
	"""The slowest leaf in this task's subtree."""
	slowest_s: float | None = None
	"""That leaf's mean observed duration."""


class ParamInfo(BaseModel):
	"""One Command param; `default` is null when `required`."""

	name: str
	type: Literal["str", "int", "float"]
	required: bool
	default: str | int | float | None = None
	help: str | None = None


class CommandInfo(BaseModel):
	"""One Command, as `camas_list` reports it."""

	name: str
	help: str | None = None
	command_preview: str
	params: tuple[ParamInfo, ...] = ()
	"""What camas_command's `params` fills, in this order."""


class ListResponse(BaseModel):
	"""The project's task catalog: every task plus the default, CI-default, and no-task-run
	names.
	"""

	tasks: tuple[TaskInfo, ...]
	commands: tuple[CommandInfo, ...] = Field(
		default=(),
		description="Side-effectful actions, run with camas_command, never camas_run.",
	)
	default: str | None = Field(
		default=None,
		description=(
			"The task declared as Config(default_task=...) — what the bare CLI runs while the "
			"developer works; null when no default_task is set or no variable holds it."
		),
	)
	github_default: str | None = Field(
		default=None,
		description=(
			"The task declared as Config(github_task=...) — what this project's CI runs; null "
			"when no github_task is set or no variable holds it. Declarative: camas never infers it "
			"from CI workflow files. A nested project in it can run other tasks in CI than in "
			"camas_run with this name."
		),
	)
	run_default: str | None = Field(
		default=None,
		description=(
			"The task a no-task camas_run runs — resolved as Claude default, else Claude check, "
			"else github_task, else default_task; null when nothing in the chain is configured "
			"or no variable holds the resolved task. With a nested project in it, camas_run without a "
			"task can run other tasks than with this name."
		),
	)
	warnings: tuple[str, ...] = Field(
		default=(),
		description="How a run of the CI task here can differ from CI, also when github_default "
		"is null, and how to run the same tasks as there.",
	)


class CheckResponse(BaseModel):
	"""Outcome of validating the project's tasks source — does it load, and does it type-check.

	`status` is the verdict; the remaining fields carry the detail an agent needs to fix
	a problem. `diagnostics` holds the eval traceback, the type-checker output, or the
	install hint, depending on `status`. `warnings` is advisory and independent of
	`status` — a scope-authoring mistake does not change the verdict.
	"""

	status: Literal["ok", "load_error", "type_error", "no_checker", "no_tasks"]
	source: str | None = None
	task_count: int | None = None
	command_count: int | None = None
	checker: Literal["ty", "mypy"] | None = None
	diagnostics: str | None = None
	warnings: tuple[str, ...] = ()
	server_version: str | None = None
	"""The camas version the MCP server is running; `null` when distribution metadata is
	unavailable.
	"""


class DocsResponse(BaseModel):
	"""Where the camas authoring guide is."""

	source: str
	"""Absolute path to the installed camas package — the API source of truth."""
	tutorial: str
	"""Where the camas README is, and each of its headings by line number."""


class InitResponse(BaseModel):
	"""Outcome of scaffolding a starter `tasks.py` — created fresh, or an existing one left
	untouched.
	"""

	status: Literal["created", "exists"]
	path: str
	"""The `tasks.py` path: the file written, or the existing one left in place."""
	content: str | None = None
	"""The scaffolded starter's content when `status` is `created`; `null` when a
	`tasks.py` already existed.
	"""


class InitRequest(BaseModel):
	"""Arguments to `camas_init`."""

	model_config = ConfigDict(extra="forbid")

	verbose: bool = Field(
		default=True,
		description=(
			"Scaffold the kitchen-sink template: every Task/Sequential/Parallel/Pipe/Config option "
			"worked and explained, including path scoping, agent_format structured output, "
			"matrix expansion, and Config(agent=Claude(fix=..., check=..., default=...)). "
			"Defaults to true here (camas_init is MCP-driven, so the fuller reference is the "
			"better default); pass false for the same minimal template `camas --init` (no "
			"--verbose) writes."
		),
	)


class ListRequest(BaseModel):
	"""Arguments to `camas_list`."""

	model_config = ConfigDict(extra="forbid")

	expand_matrix: bool = Field(
		default=False,
		description=(
			"Expand matrix tasks into their full per-axis command tree, and spell out nested "
			"tasks and the values of env variables. Off by default: the preview keeps the "
			"unexpanded template and the axes are reported under matrix_axes, which is far smaller "
			"for a matrix over many values."
		),
	)


class RunRequest(BaseModel):
	"""Arguments to `camas_run`."""

	model_config = ConfigDict(extra="forbid")

	task: str | None = Field(
		default=None,
		description="Task name to run — one of the names returned by camas_list. Omit to "
		"run the project's configured default task (also honored by 'under' and 'dry_run').",
	)
	as_github: bool = Field(
		default=False,
		description="Run what a bare `camas` runs in CI, with the tasks that nested projects run "
		"there. Not with 'task'. GITHUB_ACTIONS isn't set: a tool or a tasks.py that looks for it "
		"behaves as it does locally.",
	)
	paths: list[str] = Field(
		default_factory=list,
		description="Changed paths to scope the run to (the MCP counterpart of the CLI --paths, "
		"but relative to the project's folder; one that doesn't exist is an error, unless git "
		"knows it as deleted) — an ad-hoc scoped run of an arbitrary task. Empty runs the whole "
		"task; each {paths} "
		"command is injected with the files it covers (one covering none is dropped), while a "
		"command without {paths} can't be narrowed and always runs unless its when= excludes the "
		"changed set. Combines with 'under': the task is scoped first, then budgeted.",
	)
	under: float | None = Field(
		default=None,
		gt=0,
		description="Wall-clock budget in seconds: run only the leaves whose recorded "
		"estimate fits, mutating leaves (formatters) first then the read-only rest in "
		"parallel. Untimed leaves run (and are thereby measured); only leaves measured "
		"over budget are skipped — except a pipe kept whole for its untimed siblings, "
		"which runs its over-budget stages too — so a cold cache runs the whole tree. "
		"Omit 'task' to budget the default task; the 'budget' field of the response "
		"reports what was selected and excluded.",
	)
	dry_run: bool = Field(
		default=False,
		description="Preview the fully-resolved task tree without executing anything.",
	)
	verbosity: Literal["summary", "failures", "full"] = Field(
		default="failures",
		description="summary: pass/fail only; failures: + diagnostics, plain output cut to its last "
		"lines and the longest cut further; full: all plain output, also of passing leaves.",
	)
	jobs: int | None = Field(
		default=None,
		ge=1,
		description=f"Max concurrently running leaves ({JOBS_UNIT}); null = CAMAS_JOBS, else unbounded.",
	)
	matrix_overrides: dict[str, list[str]] = Field(
		default_factory=dict,
		description="Pin matrix axes by name, e.g. {'PY': ['3.13']}; axis names must exist.",
	)
	args: list[str] = Field(
		default_factory=list,
		description=(
			"Passthrough flags appended to a single-leaf task's command (camas's --), e.g. "
			"['tests/test_x.py::test_y', '-x']; leaf tasks only — composite tasks are rejected."
		),
	)

	@property
	def reports_failures(self) -> bool:
		return not self.dry_run and self.verbosity != "summary"


def _splice_task_enum(schema: dict[str, Any], task_names: tuple[str, ...]) -> dict[str, Any]:
	"""`schema` with the live task-name `enum` spliced onto the string branch of the
	`task` property's `anyOf` — the optional-`str` field shared by `camas_run`,
	`camas_gate`, `camas_fix`, and `camas_github_matrix`.
	"""
	for branch in schema["properties"]["task"]["anyOf"]:
		if branch.get("type") == "string":
			branch["enum"] = list(task_names)
	return schema


def run_input_schema(task_names: tuple[str, ...]) -> dict[str, Any]:
	"""`RunRequest`'s JSON Schema with the live task-name `enum` spliced into `task`.

	`task` is `str | None` (a budget run may omit it), so the enum lands on the
	string branch of the `anyOf` rather than the property itself.

	>>> schema = run_input_schema(("lint", "test"))
	>>> next(b["enum"] for b in schema["properties"]["task"]["anyOf"] if b.get("type") == "string")
	['lint', 'test']
	>>> schema["additionalProperties"]
	False
	"""
	return _splice_task_enum(RunRequest.model_json_schema(), task_names)


class CommandRequest(BaseModel):
	"""Arguments to `camas_command`."""

	model_config = ConfigDict(extra="forbid")

	name: str = Field(description="Command name — one of camas_list's commands.")
	args: list[str] = Field(
		default_factory=list,
		description="Passthrough flags appended to a single-leaf command (camas's --).",
	)
	input: str | None = Field(
		default=None,
		description="Text written to stdin, which then closes; a single-leaf or Pipe command "
		"only. Omitted: stdin is empty.",
	)
	params: dict[str, StrictStr | StrictInt | StrictFloat] = Field(
		default_factory=dict,
		description="Values for the Command's params, by name (camas_list reports them). A "
		"string parses as the CLI token would; a number fills only an int or float param.",
	)
	verbosity: Literal["summary", "failures", "full"] = Field(
		default="full",
		description="summary: pass/fail only; failures: + diagnostics; full: + the output of passing "
		"leaves, unless that makes a failing run's answer too long. Every leaf's output is cut to its "
		"last lines; its log, if written, has all of it.",
	)


def command_input_schema(command_names: tuple[str, ...]) -> dict[str, Any]:
	"""
	>>> command_input_schema(("flash",))["properties"]["name"]["enum"]
	['flash']
	>>> "enum" in command_input_schema(())["properties"]["name"]
	False
	"""
	schema: Final = CommandRequest.model_json_schema()
	if command_names:
		schema["properties"]["name"]["enum"] = list(command_names)
	return schema


class GateRequest(BaseModel):
	"""Arguments to `camas_gate`."""

	model_config = ConfigDict(extra="forbid")

	paths: list[str] = Field(
		default_factory=list,
		description="Changed paths, relative to the project's folder, to scope the gate to; one that "
		"doesn't exist is an error, unless git knows it as deleted — a camas fixer subagent passes "
		"the "
		"edited files. Empty gates the whole task; each {paths} command is injected with the "
		"files it covers (one covering none is dropped), while a command without {paths} can't "
		"be narrowed and always runs unless its when= excludes the changed set.",
	)
	task: str | None = Field(
		default=None,
		description="Task to gate — one of the names from camas_list. Omit to gate the project's "
		"default task.",
	)
	under: float | None = Field(
		default=None,
		gt=0,
		description="Wall-clock budget in seconds for the checks: leaves measured to exceed it are "
		"skipped — except the over-budget stages of a pipe kept whole for its untimed "
		"siblings — and untimed leaves run (and get measured). The fix camas_gate settles "
		"first is not budgeted.",
	)
	only_scoped_fixes: bool = Field(
		default=False,
		description="Skip the fix commands without {paths}, which may rewrite files outside "
		"`paths` that another agent is editing, and every pipe in which such a stage is marked "
		"mutates=True.",
	)
	jobs: int | None = Field(
		default=None,
		ge=1,
		description=f"Max concurrently running leaves ({JOBS_UNIT}); null = CAMAS_JOBS, else unbounded.",
	)


class FixRequest(BaseModel):
	"""Arguments to `camas_fix`."""

	model_config = ConfigDict(extra="forbid")

	paths: list[str] = Field(
		default_factory=list,
		description="Changed paths, relative to the project's folder, to scope the fix to; one that "
		"doesn't exist is an error, unless git knows it as deleted — a camas fixer subagent passes "
		"the "
		"edited files. Empty runs the whole fix node; each {paths} command is injected with the "
		"files it covers (one covering none is dropped), while a command without {paths} can't "
		"be narrowed and always runs unless its when= excludes the changed set.",
	)
	task: str | None = Field(
		default=None,
		description="Task to fix — one of the names from camas_list. Omit to run the project's "
		"registered agent fix node (Config.agent.fix).",
	)
	jobs: int | None = Field(
		default=None,
		ge=1,
		description=f"Max concurrently running leaves ({JOBS_UNIT}); null = CAMAS_JOBS, else unbounded.",
	)


def fix_input_schema(task_names: tuple[str, ...]) -> dict[str, Any]:
	"""`FixRequest`'s JSON Schema with the live task-name `enum` spliced into `task`.

	>>> schema = fix_input_schema(("lint", "test"))
	>>> next(b["enum"] for b in schema["properties"]["task"]["anyOf"] if b.get("type") == "string")
	['lint', 'test']
	>>> schema["additionalProperties"]
	False
	"""
	return _splice_task_enum(FixRequest.model_json_schema(), task_names)


class GateRerun(BaseModel):
	"""The exact gate invocation that produced a verdict — a self-describing handle a higher
	fixer tier (or the main agent) re-issues to re-gate the same scope.
	"""

	root: str = "."
	"""The project directory gated, which `paths` start at."""
	task: str | None = None
	"""The named task gated, or null for the project's check node."""
	paths: tuple[str, ...] = ()
	"""The (repo-relative) changed paths the run was scoped to; empty means the whole check node."""
	under: float | None = None
	"""The wall-clock budget applied, if any."""
	only_scoped_fixes: bool = False


class GateResponse(BaseModel):
	"""The SA-delegation gate's verdict: how to route the batch, and the residual that decided it."""

	decision: Literal["continue", "block"]
	"""`block` when a residual needs reasoning, else `continue` when the checks pass."""
	residual_class: Literal["green", "needs_reasoning"]
	diagnostics: tuple[AgentEnvelope, ...] | None = None
	"""The failures, in order. A failed pipe has an envelope under its own name and then one for each
	earlier stage that failed, or only the latter when its last stage never ran. Null when the
	checks pass."""
	budget: BudgetReport | None = None
	"""How `under` partitioned the checks, when a budget was given."""
	nothing_ran: str | None = None
	"""Why nothing ran, when nothing did — the cause line the other surfaces print, carried to
	the agent-facing text."""
	fix_note: str | None = None
	"""Why the autofix that runs before the checks may have left something unfixed: it failed, or
	some of it could not run."""
	rerun: GateRerun
	"""The invocation that produced this verdict — the handle to re-gate the same scope."""


def gate_input_schema(task_names: tuple[str, ...]) -> dict[str, Any]:
	"""`GateRequest`'s JSON Schema with the live task-name `enum` spliced into `task`.

	>>> schema = gate_input_schema(("lint", "test"))
	>>> next(b["enum"] for b in schema["properties"]["task"]["anyOf"] if b.get("type") == "string")
	['lint', 'test']
	>>> schema["additionalProperties"]
	False
	"""
	return _splice_task_enum(GateRequest.model_json_schema(), task_names)


class GithubMatrixRequest(BaseModel):
	"""Arguments to `camas_github_matrix`."""

	model_config = ConfigDict(extra="forbid")

	task: str | None = Field(
		default=None,
		description="Task whose fan-out to emit — one of the names from camas_list. Omit to use "
		"the project's default task.",
	)
	matrix_overrides: dict[str, list[str]] = Field(
		default_factory=dict,
		description="Pin matrix axes by name before emitting, e.g. {'PY': ['3.13']}; axis names "
		"must exist. A variants= key filters to the bundles binding those values. Mirrors the "
		"CLI's --PY/--matrix overrides.",
	)
	shape: Literal["auto", "axes", "variants", "tasks"] = Field(
		default="auto",
		description="Which projection to emit: 'axes' (a matrix= cross product as "
		"object-of-arrays), 'variants' (coupled cells as GHA include: entries), 'tasks' (one job "
		"per child of a Parallel, dispatched by binding name), or 'auto' (derive it from the "
		"task). Pin the shape in the workflow's discover step so a later tasks.py refactor fails "
		"loudly instead of silently reshaping the matrix.",
	)


class GithubMatrixResponse(BaseModel):
	"""A task's fan-out as a GitHub Actions `strategy.matrix` object."""

	task: str
	"""The task the matrix was emitted for."""
	shape: Literal["axes", "variants", "tasks"]
	"""Which projection this is — pass it back as `shape` (or `--github-matrix=<shape>`) to
	pin it, so a later `tasks.py` change cannot silently reshape the workflow's matrix."""
	matrix: dict[str, list[str] | list[dict[str, str]]]
	"""The `strategy.matrix` object, verified to expand to exactly the jobs camas runs: axis
	name → its distinct values in first-seen order for `axes`/`tasks`, or
	`{"include": [cell, ...]}` for `variants`. Serialize compact for `$GITHUB_OUTPUT`."""
	job_command: str
	"""The `run:` line a consuming job uses, as a template to adapt — not a task camas runs."""


def github_matrix_input_schema(task_names: tuple[str, ...]) -> dict[str, Any]:
	"""`GithubMatrixRequest`'s JSON Schema with the live task-name `enum` spliced into `task`.

	>>> schema = github_matrix_input_schema(("lint", "matrix"))
	>>> next(b["enum"] for b in schema["properties"]["task"]["anyOf"] if b.get("type") == "string")
	['lint', 'matrix']
	>>> schema["additionalProperties"]
	False
	"""
	return _splice_task_enum(GithubMatrixRequest.model_json_schema(), task_names)
