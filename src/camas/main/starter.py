# /// script
# requires-python = ">=3.10"
# dependencies = ["camas[mcp]"]
# ///
"""Project tasks — run with `camas`.

Every task below is a cross-platform placeholder (`python -c ...`);
replace the placeholders with your real commands:

	lint = Task("ruff check .")
	test = Task("cargo test", cwd=Path("rust"))
	build = Task("npm run build")

The `# /// script` block above is optional PEP 723 inline metadata. With
it (plus the `__main__` block at the bottom), PEP 723-aware tools can run
this file standalone — `uv run tasks.py`, `pipx run tasks.py` — building
a throwaway env with camas installed; handy for non-Python projects. It is
also where camas gets version-pinned (`dependencies = ["camas[mcp]>=X.Y"]`).
Both are inert under plain `camas`; delete them if you don't want the
standalone path.
"""

from camas import Claude, Config, Parallel, Task, by_suffix, run_cli

# A leaf is any shell command, shlex-split (so quote the -c payload). A bare
# string inside Sequential/Parallel coerces to an anonymous Task; tuple form
# Task(("python", "-c", "...")) skips shlex when quoting gets hairy.
hello = Task("python -c \"print('hello from camas')\"")

# matrix= clones the subtree per axis value, interpolating {NAME} into
# cmd/env/cwd; env= is scoped to the subtree. Pin an axis from the CLI:
# camas greet --NAME Grace
greet = Parallel(
	Task("python -c \"import os; print(os.environ['GREETING'] + ', {NAME}!')\""),
	matrix={"NAME": ("Ada", "Grace")},
	env={"GREETING": "hello"},
	help="say hello to everyone at once",
)

# `+` chains tasks into a Sequential, which runs them in order and stops at the
# first failure; `|` gathers them into a Parallel, which runs them concurrently.
# They nest freely (`+` binds tighter than `|`, so parenthesize), and
# Sequential(...) / Parallel(...) spell the same trees out. The binding name is
# the task name (this defines `ci`); pass name= only to rename, or to name a
# nested, anonymous group.
ci = hello + (greet | "python --version")

# Your deterministic, behavior-preserving auto-fixers, with {paths} so a run scopes to the
# changed files. Register the node (named anything) to Config.agent.fix below; the camas_gate
# tool settles it over the changed files before checking, and the Claude Code Stop hook runs it at
# every turn end, for free. Replace the placeholder with your real fixers, e.g.:
#   fix = Task("ruff check --fix {paths}", mutates=True, paths=by_suffix((".py", ".pyi")))
#   fix = Sequential(Task("ruff check --fix {paths}", mutates=True), Task("ruff format {paths}", mutates=True), paths=by_suffix((".py", ".pyi")))
fix = Task('python -c "" {paths}', mutates=True, paths=by_suffix((".py", ".pyi")))

# Config is discovered by type, under any binding name (here `_`): bare `camas` runs
# default_task — or github_task under GitHub Actions, falling back to default_task when unset.
# agent= wires the Claude Code plugin: agent.fix is the registered fix node above; the gate
# checks default_task (override with Claude(fix=..., check=...)). A checking
# leaf can add agent_format=("--output-format sarif", "sarif") for machine-readable agent runs.
_ = Config(default_task=ci, agent=Claude(fix=fix))

# The PEP 723 standalone flow (see the docstring): running this file directly
# (`uv run tasks.py <task>`) dispatches through camas. Inert when the `camas`
# command discovers this file itself.
if __name__ == "__main__":
	run_cli(globals())
