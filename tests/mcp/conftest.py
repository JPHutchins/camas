# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

"""Fixtures shared by the mcp tests."""

from __future__ import annotations

import asyncio
from contextlib import suppress
from typing import TYPE_CHECKING, NamedTuple

import pytest

if TYPE_CHECKING:
	from collections.abc import AsyncGenerator, Callable
	from pathlib import Path


class LeafConnection(NamedTuple):
	reader: asyncio.StreamReader
	writer: asyncio.StreamWriter

	def release(self) -> None:
		self.writer.write(b"x")

	async def closed(self) -> None:
		with suppress(ConnectionError):
			assert await asyncio.wait_for(self.reader.read(), 15) == b""


class LeafLine(NamedTuple):
	"""Each leaf running ``write_leaf``'s script holds a connection open until it is released or
	dies, which tells a test on any platform when a leaf runs and when it is gone."""

	port: int
	connections: asyncio.Queue[LeafConnection]

	def write_leaf(self, project: Path) -> None:
		(project / "leaf.py").write_text(
			"import socket\n"
			f"with socket.create_connection(('127.0.0.1', {self.port})) as line:\n"
			"\tline.recv(1)\n"
		)

	async def started(self) -> LeafConnection:
		return await asyncio.wait_for(self.connections.get(), 30)


@pytest.fixture
async def leaf_line() -> AsyncGenerator[LeafLine]:
	connections: asyncio.Queue[LeafConnection] = asyncio.Queue()

	async def connected(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
		await connections.put(LeafConnection(reader, writer))

	server = await asyncio.start_server(connected, "127.0.0.1", 0)
	try:
		yield LeafLine(server.sockets[0].getsockname()[1], connections)
	finally:
		server.close()


@pytest.fixture
def venv_camas() -> Callable[[Path], Path]:
	"""Build a ``camas`` inside a virtual environment rooted at the given path, and return it — the
	``pyvenv.cfg`` beside the script directory is what makes the environment one, so it is what the
	detection reads.
	"""

	def build(root: Path) -> Path:
		(root / "bin").mkdir(parents=True)
		(root / "pyvenv.cfg").write_text("home = /usr\n", encoding="utf-8")
		(root / "bin" / "camas").write_text("", encoding="utf-8")
		return root / "bin" / "camas"

	return build
