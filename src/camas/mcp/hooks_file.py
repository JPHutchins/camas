# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Final, Literal, TypedDict

from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
	from collections.abc import Mapping, Sequence

HOOK_TOOL: Final = "camas_hook"
STOP_NUDGE_UNDER: Final = "5s"
NUDGE_EXIT: Final = 3


class HookHandler(BaseModel):
	model_config = ConfigDict(extra="allow")

	type: str


class HookGroup(BaseModel):
	model_config = ConfigDict(extra="allow")

	hooks: list[HookHandler]
	matcher: str = ""


class SettingsFile(BaseModel):
	model_config = ConfigDict(extra="allow")

	hooks: dict[str, list[HookGroup]] = Field(default_factory=dict)


class Group(TypedDict):
	hooks: list[Mapping[str, object]]


class MatchedGroup(Group):
	matcher: str


class CommandHook(TypedDict):
	type: Literal["command"]
	command: str


RewakeHook = TypedDict(
	"RewakeHook",
	{
		"type": Literal["command"],
		"command": str,
		"async": Literal[True],
		"asyncRewake": Literal[True],
	},
)


class McpToolHook(TypedDict):
	type: Literal["mcp_tool"]
	server: str
	tool: str
	input: Mapping[str, str]


def with_camas_groups(
	existing: Mapping[str, Sequence[Group]], launch: str, *, server: str
) -> dict[str, list[Group]]:
	ours: Final = camas_groups(launch, server=server)
	kept: Final = {
		event: users
		for event, groups in existing.items()
		if (users := user_groups(groups, server=server)) or not groups or event in ours
	}
	return {
		**kept,
		**{event: [*kept.get(event, ()), *groups] for event, groups in ours.items()},
	}


def camas_groups(launch: str, *, server: str) -> Mapping[str, Sequence[Group]]:
	fix: Final[CommandHook] = {"type": "command", "command": fix_command(launch)}
	nudge: Final[RewakeHook] = {
		"type": "command",
		"command": nudge_command(launch),
		"async": True,
		"asyncRewake": True,
	}
	caller: Final[MatchedGroup] = {
		"matcher": f"mcp__{server}__.*",
		"hooks": [hook_tool_call(server, {"call": "${tool_use_id}"})],
	}
	return {
		"PreToolUse": [caller],
		"SubagentStop": [
			{
				"hooks": [
					hook_tool_call(
						server,
						{
							"agent": "${agent_id}",
							"agent_type": "${agent_type}",
							"transcript": "${agent_transcript_path}",
							"blocked": "${stop_hook_active}",
							"under": STOP_NUDGE_UNDER,
						},
					)
				]
			}
		],
		"Stop": [{"hooks": [fix, nudge]}],
	}


def hook_tool_call(server: str, event_input: Mapping[str, str]) -> McpToolHook:
	return {
		"type": "mcp_tool",
		"server": server,
		"tool": HOOK_TOOL,
		"input": {"event": "${hook_event_name}", "cwd": "${cwd}", **event_input},
	}


def fix_command(launch: str) -> str:
	"""
	>>> fix_command("camas mcp")
	'camas mcp fix || exit 0'
	"""
	return f"{launch} fix || exit 0"


def nudge_command(launch: str) -> str:
	"""
	>>> nudge_command("camas mcp")
	'camas mcp gate --under 5s --nudge --nudge-exit 3; [ $? -ne 3 ] || exit 2'
	"""
	return (
		f"{launch} gate --under {STOP_NUDGE_UNDER} --nudge --nudge-exit {NUDGE_EXIT}; "
		f"[ $? -ne {NUDGE_EXIT} ] || exit 2"
	)


def user_groups(groups: Sequence[Group], *, server: str) -> list[Group]:
	return [
		{**group, "hooks": users}
		for group in groups
		if (users := [hook for hook in group["hooks"] if not is_camas_hook(hook, server=server)])
		or not group["hooks"]
	]


_CAMAS_COMMAND_RE: Final = re.compile(r"\bmcp (?:fix|gate)\b")


def is_camas_hook(hook: Mapping[str, object], *, server: str) -> bool:
	"""
	>>> is_camas_hook({"type": "command", "command": "uv run camas mcp fix"}, server="camas")
	True
	>>> is_camas_hook(
	...     {"type": "command", "command": "guard", "args": ["camas mcp fix"]}, server="camas"
	... )
	False
	>>> is_camas_hook(
	...     {"type": "mcp_tool", "server": "camas", "tool": "camas_hook"}, server="camas"
	... )
	True
	>>> is_camas_hook(
	...     {"type": "mcp_tool", "server": "camas", "tool": "camas_check"}, server="camas"
	... )
	False
	"""
	match hook:
		case {"type": "command", "args": _}:
			return False
		case {"type": "command", "command": str(command)}:
			return _CAMAS_COMMAND_RE.search(command) is not None
		case {"type": "mcp_tool", "server": hook_server, "tool": tool}:
			return (hook_server, tool) == (server, HOOK_TOOL)
		case _:
			return False
