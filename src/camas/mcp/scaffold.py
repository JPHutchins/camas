# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import json
import shlex
import shutil
import sys
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, Literal, TypeAlias, cast

if sys.version_info >= (3, 11):
	from typing import assert_never
else:  # pragma: no cover
	from typing_extensions import assert_never

from pydantic import ValidationError

from ..core.project import search_path
from ..core.timings import ensure_camas_dir
from ..v0.config import DEFAULT_CAMAS_DIR
from .environment import local_camas, local_environment
from .extra import launches_without_extra, missing_extra_error
from .gitignore import warn_uncommittable
from .hooks_file import (
	HOOK_TOOL,
	SettingsFile,
	fix_command,
	nudge_command,
	with_camas_groups,
)
from .versions import installed_version_spec, outdated_project_error

if TYPE_CHECKING:
	from .environment import LocalEnvironment
	from .hooks_file import Group

SERVER_NAME: Final = "camas"
MCP_JSON_PATH: Final = Path(".mcp.json")
SETTINGS_PATH: Final = Path(".claude/settings.json")
AGENT_DIR: Final = Path(".claude/agents")
SKILL_PATH: Final = Path(".claude/skills/gate/SKILL.md")

Launcher: TypeAlias = Literal["uv", "uvx", "camas"]
LAUNCHERS: Final[tuple[Launcher, ...]] = ("uv", "uvx", "camas")


def tasks_py_path() -> Path | None:
	return next(
		(d / "tasks.py" for d in search_path(Path.cwd()) if (d / "tasks.py").is_file()), None
	)


def pep723_tasks_py_in_cwd() -> Path | None:
	tasks_py = Path.cwd() / "tasks.py"
	if not tasks_py.is_file():
		return None
	from ..main.pep723 import camas_requirement_from

	if camas_requirement_from(tasks_py) is not None:
		return tasks_py
	return None


def resolve_pin() -> str | None:
	tasks_py = tasks_py_path()
	if tasks_py is None:
		return None
	from ..main.pep723 import camas_requirement_from, with_mcp_extra

	req = camas_requirement_from(tasks_py)
	if req is None:
		return None
	return with_mcp_extra(req)


PRINT_WIDTH: Final = 80


def dumps_prettier(value: object, *, level: int = 0, col: int = 0) -> str:
	"""
	>>> print(dumps_prettier({"command": "uvx", "args": ["camas[mcp]==0.1.27", "mcp"]}))
	{
	  "command": "uvx",
	  "args": ["camas[mcp]==0.1.27", "mcp"]
	}
	>>> print(dumps_prettier({"hooks": [{"command": "camas mcp fix"}]}))
	{
	  "hooks": [
	    {
	      "command": "camas mcp fix"
	    }
	  ]
	}
	>>> dumps_prettier({})
	'{}'
	"""
	if isinstance(value, dict):
		mapping = cast("dict[str, object]", value)
		if not mapping:
			return "{}"
		pad = "  " * (level + 1)
		body = ",\n".join(
			f"{pad}{json.dumps(k)}: "
			f"{dumps_prettier(v, level=level + 1, col=len(pad) + len(json.dumps(k)) + 2)}"
			for k, v in mapping.items()
		)
		return "{\n" + body + "\n" + "  " * level + "}"
	if isinstance(value, list):
		items = cast("list[object]", value)
		if not items:
			return "[]"
		inline = json.dumps(items)
		if all(not isinstance(e, (dict, list)) for e in items) and col + len(inline) <= PRINT_WIDTH:
			return inline
		pad = "  " * (level + 1)
		body = ",\n".join(f"{pad}{dumps_prettier(e, level=level + 1, col=len(pad))}" for e in items)
		return "[\n" + body + "\n" + "  " * level + "]"
	return json.dumps(value)


def write_mcp_json(argv: list[str], *, launcher: Launcher | None = None) -> int:
	mcp_json_path: Final = Path.cwd() / MCP_JSON_PATH
	existing = parse_json_object(mcp_json_path) if mcp_json_path.exists() else {}
	if existing is None:
		print(f"error: {mcp_json_path} is not a readable JSON object", file=sys.stderr)
		return 2
	servers = existing.setdefault("mcpServers", {})
	if not isinstance(servers, dict):
		print(f"error: {mcp_json_path} has a non-object 'mcpServers'", file=sys.stderr)
		return 2
	pin = resolve_pin()
	resolved = launch_command(pin=pin, launcher=launcher)
	if resolved is None:
		print(no_launcher_error(f"a portable {mcp_json_path}", launcher), file=sys.stderr)
		return 2
	command, args = resolved
	if launches_without_extra((command, *args), uv_project_root() or Path.cwd()):
		print(missing_extra_error(claude=False), file=sys.stderr)
		return 2
	servers[SERVER_NAME] = {"type": "stdio", "command": command, "args": args}
	camas_dir: Final = Path.cwd() / DEFAULT_CAMAS_DIR
	camas_dir_note: Final = (
		f"  created {camas_dir} for run logs and timing estimates; delete it to opt out.\n"
		if not camas_dir.exists()
		else ""
	)
	try:
		ensure_camas_dir(camas_dir)
	except OSError as exc:
		print(f"warning: cannot create {camas_dir}: {exc}", file=sys.stderr)
	mcp_json_path.write_text(dumps_prettier(existing) + "\n", encoding="utf-8")
	print(
		f"Wrote the {SERVER_NAME!r} MCP server to {mcp_json_path}\n"
		f"  command: {command} {' '.join(args)}\n"
		f"{camas_dir_note}"
		f"\n{portability_note(command)} Reload Claude Code, approve the server, "
		"then ask it to call camas_list."
	)
	warn_uncommittable(
		(MCP_JSON_PATH.as_posix(),),
		consequence="a teammate who clones this repo will not get the camas MCP server entry",
	)
	return 0


def uvx_spec(pin: str | None) -> str:
	return pin if pin is not None else installed_version_spec(version("camas"))


def uv_command(tail: list[str]) -> tuple[Launcher, list[str]] | None:
	if uv_project_root() is not None:
		return "uv", ["run", "camas", *tail]
	tasks_py = pep723_tasks_py_in_cwd()
	if tasks_py is not None:
		return "uv", ["run", tasks_py.name, *tail]
	return None


def launch_command(
	*, pin: str | None = None, launcher: Launcher | None = None
) -> tuple[Launcher, list[str]] | None:
	tail = ["mcp"]
	if launcher == "uv":
		return uv_command(tail) if shutil.which("uv") is not None else None
	if launcher == "uvx":
		return ("uvx", [uvx_spec(pin), *tail]) if shutil.which("uvx") is not None else None
	if launcher == "camas":
		return ("camas", tail) if shutil.which("camas") is not None else None
	if shutil.which("uv") is not None:
		found = uv_command(tail)
		if found is not None:
			return found
	camas_path = shutil.which("camas")
	if camas_path is not None and local_environment(camas_path) is not None:
		return "camas", tail
	if shutil.which("uvx") is not None:
		return "uvx", [uvx_spec(pin), *tail]
	if camas_path is not None:
		return "camas", tail
	return None


def no_launcher_error(target: str, launcher: Launcher | None) -> str:
	if launcher == "uv":
		return (
			f"error: cannot write {target} — --launcher uv requires uv on PATH and either a "
			"uv.lock project or a PEP 723 tasks.py in this directory.\n  Add one, or drop "
			"--launcher to auto-detect."
		)
	if launcher == "uvx":
		return (
			f"error: cannot write {target} — --launcher uvx requires uvx on PATH.\n"
			"  Install uv, or drop --launcher to auto-detect."
		)
	if launcher == "camas":
		return (
			f"error: cannot write {target} — --launcher camas requires camas on PATH.\n"
			"  Install it on PATH, or drop --launcher to auto-detect."
		)
	return (
		f"error: cannot write {target} — no uv.lock found and camas is not on PATH.\n"
		"  Add camas to a uv project (uv add camas) or install it on PATH, then retry."
	)


def uv_project_root() -> Path | None:
	return next((d for d in search_path(Path.cwd()) if (d / "uv.lock").is_file()), None)


def camas_note(environment: LocalEnvironment | None) -> str:
	match environment:
		case "venv":
			return (
				"This entry runs the camas in the virtual environment active here, so tasks see the "
				"tools installed there; commit it, and have that environment active before starting "
				"the client."
			)
		case "nix":
			return (
				"This entry runs the flake-provided camas, so tasks see the devShell's toolchain; "
				"commit it, and enter the devShell before starting the client."
			)
		case None:
			return "This entry is portable if your team installs camas on PATH; commit it to share."
		case _:
			assert_never(environment)


def portability_note(command: Launcher) -> str:
	match command:
		case "uv":
			return (
				"This entry is portable; uv resolves camas from the lockfile or the PEP 723 header "
				"in tasks.py."
			)
		case "uvx":
			return "This entry is portable; uvx downloads and runs camas[mcp] from PyPI."
		case "camas":
			return camas_note(local_camas())
		case _:
			assert_never(command)


def parse_json_object(path: Path) -> dict[str, Any] | None:
	try:
		loaded: object = json.loads(path.read_text(encoding="utf-8"))
	except (OSError, ValueError):
		return None
	return cast("dict[str, Any]", loaded) if isinstance(loaded, dict) else None


def launch_command_str(*, pin: str | None = None, launcher: Launcher | None = None) -> str | None:
	pair = launch_command(pin=pin, launcher=launcher)
	if pair is None:
		return None
	cmd, args = pair
	return shlex.join((cmd, *args))


def write_hooks(argv: list[str], *, launcher: Launcher | None = None) -> int:
	settings_path = Path.cwd() / SETTINGS_PATH
	try:
		raw: object = json.loads(settings_path.read_text(encoding="utf-8"))
	except OSError:
		raw = {}
	except ValueError:
		print(f"error: {settings_path} is not valid JSON", file=sys.stderr)
		return 2
	if not isinstance(raw, dict):
		print(f"error: {settings_path} is not a JSON object", file=sys.stderr)
		return 2
	try:
		SettingsFile.model_validate(raw)
	except ValidationError as e:
		print(f"error: {settings_path}: {e}", file=sys.stderr)
		return 2
	pin = resolve_pin()
	launch_str = launch_command_str(pin=pin, launcher=launcher)
	if launch_str is None:
		print(no_launcher_error("portable hooks", launcher), file=sys.stderr)
		return 2
	settings: Final = cast("dict[str, object]", raw)
	settings_path.parent.mkdir(parents=True, exist_ok=True)
	settings_path.write_text(
		dumps_prettier(
			{
				**settings,
				"hooks": with_camas_groups(
					cast("dict[str, list[Group]]", settings.get("hooks", {})),
					launch_str,
					server=SERVER_NAME,
				),
			}
		)
		+ "\n",
		encoding="utf-8",
	)
	print(
		f"Wrote the camas hooks to {settings_path}\n"
		f"  PreToolUse:         {HOOK_TOOL} notes which checkout calls a camas tool\n"
		f"  SubagentStop:       {HOOK_TOOL} gates a subagent's work before it hands back\n"
		f"  Stop (fix):         {fix_command(launch_str)}\n"
		f"  Stop (async nudge): {nudge_command(launch_str)}"
	)
	return 0


AGENT_TEMPLATES: Final = (
	("claude_agent_lint_haiku.md", "camas-lint-fixer-haiku.md"),
	("claude_agent_lint_sonnet.md", "camas-lint-fixer-sonnet.md"),
	("claude_agent_test_fixer.md", "camas-test-fixer.md"),
)


CLAUDE_TARGETS: Final = (
	SETTINGS_PATH.as_posix(),
	*((AGENT_DIR / dest).as_posix() for _, dest in AGENT_TEMPLATES),
	SKILL_PATH.as_posix(),
)


def write_agent_skill_templates() -> None:
	cwd = Path.cwd()
	agent_dir = cwd / AGENT_DIR
	skill_path = cwd / SKILL_PATH
	agent_dir.mkdir(parents=True, exist_ok=True)
	skill_path.parent.mkdir(parents=True, exist_ok=True)
	templates_dir = Path(__file__).parent.parent / "main"
	for source, dest in AGENT_TEMPLATES:
		(agent_dir / dest).write_text(
			(templates_dir / source).read_text(encoding="utf-8"), encoding="utf-8"
		)
	skill_path.write_text(
		(templates_dir / "claude_gate_skill.md").read_text(encoding="utf-8"), encoding="utf-8"
	)


def write_claude(argv: list[str], *, launcher: Launcher | None = None) -> int:
	launch: Final = launch_command(pin=resolve_pin(), launcher=launcher)
	uv_root: Final = uv_project_root() or Path.cwd()
	if launch is not None and launches_without_extra((launch[0], *launch[1]), uv_root):
		print(missing_extra_error(claude=True), file=sys.stderr)
		return 2
	outdated: Final = (
		outdated_project_error(launch, uv_root=uv_root, launcher=launcher)
		if launch is not None
		else None
	)
	if outdated is not None:
		print(outdated, file=sys.stderr)
		return 2
	rc = write_mcp_json(argv, launcher=launcher)
	if rc != 0:
		return rc
	rc = write_hooks(argv, launcher=launcher)
	if rc != 0:
		return rc
	write_agent_skill_templates()
	cwd = Path.cwd()
	agent_lines = "\n".join(
		f"Wrote {dest} to {cwd / AGENT_DIR / dest}" for _, dest in AGENT_TEMPLATES
	)
	print(
		f"{agent_lines}\n"
		f"Wrote gate skill to {cwd / SKILL_PATH}\n"
		f"\nClaude Code is configured. Reload for changes to take effect."
	)
	warn_uncommittable(
		CLAUDE_TARGETS,
		consequence=(
			"a teammate who clones this repo will not get the camas hooks, fixer agents, or gate "
			"skill, so the fix/gate loop stays per-developer"
		),
	)
	return 0
