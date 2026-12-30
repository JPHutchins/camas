# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

"""Keeps the answer to a failing run small enough to reach the agent."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Final

if TYPE_CHECKING:
	from collections.abc import Callable

	from . import wire

ANSWER_CHARS: Final = 30_000
WARNINGS_CHARS: Final = 2_000
"""What `warnings` gets of that: some are known only after the findings are cut."""
ALL_FINDINGS_CHARS: Final = 5_000
"""What the findings of a run get together, however long the rest of the answer is."""
FINDING_CHARS: Final = 100
"""What each of them gets, however many there are."""


def longest_finding(envelopes: tuple[wire.AgentEnvelope, ...], size: int) -> int | None:
	"""The `json_chars` to cut longer findings to, or None when an answer of that size is fine."""
	lengths: Final = tuple(
		json_chars(text)
		for envelope in envelopes
		for text in (envelope.payload, envelope.output)
		if text is not None
	)
	return common_length(
		lengths,
		max(ANSWER_CHARS - size + sum(lengths), ALL_FINDINGS_CHARS, FINDING_CHARS * len(lengths)),
	)


def common_length(lengths: tuple[int, ...], room: int) -> int | None:
	"""
	>>> common_length((10, 90, 80), 110), common_length((10, 90, 80), 180)
	(50, None)
	"""
	if sum(lengths) <= room:
		return None
	share: Final = room // len(lengths)
	longer: Final = tuple(length for length in lengths if length > share)
	return share if longer == lengths else common_length(longer, room - sum(lengths) + sum(longer))


def fitted(cut_to: Callable[[int], str], room: int, chars: int) -> str:
	r"""
	>>> fitted(lambda chars: ("\n" * 9)[:chars], room=5, chars=9), fitted(str, room=-1, chars=9)
	('\n\n', '')
	"""
	text: Final = cut_to(chars) if room > 0 else ""
	if json_chars(text) <= max(room, 0):
		return text
	return fitted(cut_to, room, min(chars, len(text)) * room // json_chars(text))


def json_chars(value: object) -> int:
	r"""
	>>> json_chars("a\n"), json_chars({"a": 1})
	(3, 7)
	"""
	encoded: Final = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
	return len(encoded) - 2 if isinstance(value, str) else len(encoded)


def link_chars(name: str, log: str) -> int:
	"""As Claude Code writes out the link to a log for the model."""
	return len(f"[Resource link: {name}] {Path(log).as_uri()} (Full output of task {name!r})\n")
