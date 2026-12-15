# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import itertools
from typing import Final

from .anchors import prose

RULE: Final = "<hr>"


def ruled(lines: tuple[str, ...]) -> tuple[str, ...]:
	opens, closes = outermost_details(lines)
	return tuple(
		piece
		for index, line in enumerate(lines)
		for piece in (
			(RULE, line)
			if opens[index] and not separated(lines, closes, previous_text(lines, index))
			else (line, RULE)
			if closes[index] and not is_rule(lines, following_text(lines, index))
			else (line,)
		)
	)


def outermost_details(lines: tuple[str, ...]) -> tuple[tuple[bool, ...], tuple[bool, ...]]:
	outside_fences = frozenset(number - 1 for number, _ in prose(lines))
	steps = tuple(
		(1 if line.lstrip().startswith("<details") else -1 if line.strip() == "</details>" else 0)
		if index in outside_fences
		else 0
		for index, line in enumerate(lines)
	)
	depths = tuple(itertools.accumulate(steps, initial=0))[:-1]
	return (
		tuple(step == 1 and depth == 0 for step, depth in zip(steps, depths, strict=True)),
		tuple(step == -1 and depth == 1 for step, depth in zip(steps, depths, strict=True)),
	)


def separated(lines: tuple[str, ...], closes: tuple[bool, ...], index: int | None) -> bool:
	return index is not None and (is_rule(lines, index) or closes[index])


def is_rule(lines: tuple[str, ...], index: int | None) -> bool:
	return index is not None and lines[index].strip() == RULE


def previous_text(lines: tuple[str, ...], index: int) -> int | None:
	return next((before for before in range(index - 1, -1, -1) if lines[before].strip()), None)


def following_text(lines: tuple[str, ...], index: int) -> int | None:
	return next((after for after in range(index + 1, len(lines)) if lines[after].strip()), None)
