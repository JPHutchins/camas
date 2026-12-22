# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

"""A stand-in camas MCP server for the hook contract test: append every call it receives to the log
named by ``argv[1]``, and block each ``probe-worker`` subagent's first stop. Like the real server, it
answers ``camas_hook`` without listing it."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server


async def main(log: Path) -> None:
	server: Server[object] = Server("camas")

	async def list_tools(_: types.ListToolsRequest) -> types.ServerResult:
		return types.ServerResult(
			types.ListToolsResult(
				tools=[
					types.Tool(
						name="whereami",
						description="Report where this call came from.",
						inputSchema={"type": "object", "properties": {}},
					)
				]
			)
		)

	async def call_tool(request: types.CallToolRequest) -> types.ServerResult:
		meta = request.params.meta
		arguments = request.params.arguments or {}
		with log.open("a", encoding="utf-8") as file:
			file.write(
				json.dumps(
					{
						"tool": request.params.name,
						"arguments": arguments,
						"call": (meta.model_extra or {}).get("claudecode/toolUseId")
						if meta
						else None,
					}
				)
				+ "\n"
			)
		first_stop = (
			arguments.get("agent_type") == "probe-worker" and arguments.get("blocked") == "false"
		)
		reply = {"decision": "block", "reason": "Reply with the word done."} if first_stop else {}
		return types.ServerResult(
			types.CallToolResult(content=[types.TextContent(type="text", text=json.dumps(reply))])
		)

	server.request_handlers[types.ListToolsRequest] = list_tools
	server.request_handlers[types.CallToolRequest] = call_tool
	async with stdio_server() as (read, write):
		await server.run(read, write, server.create_initialization_options())


if __name__ == "__main__":
	asyncio.run(main(Path(sys.argv[1])))
