# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

from __future__ import annotations

import sys
from itertools import accumulate, pairwise
from typing import TYPE_CHECKING, Final

if sys.version_info >= (3, 11):
	from typing import assert_never
else:  # pragma: no cover
	from typing_extensions import assert_never

from ..v0.task import Parallel, Pipe, Sequential, Task, TaskNode
from .leaf_state import ChainLink, LeafInfo

if TYPE_CHECKING:
	from collections.abc import Iterator


def iter_leaves(
	node: TaskNode,
	depth: int,
	is_last_chain: tuple[ChainLink, ...],
) -> Iterator[LeafInfo]:
	match node:
		case Task():
			yield LeafInfo(node, depth, is_last_chain)
		case Sequential(tasks=children) | Parallel(tasks=children) | Pipe(tasks=children):
			parent_is_par: Final = isinstance(node, Parallel)
			last_i: Final = len(children) - 1
			for i, child in enumerate(children):
				link = ChainLink(is_last=i == last_i, parent_is_parallel=parent_is_par)
				yield from iter_leaves(child, depth + 1, (*is_last_chain, link))
		case _:
			assert_never(node)


def flatten_leaves(task: TaskNode) -> tuple[LeafInfo, ...]:
	return tuple(iter_leaves(task, depth=0, is_last_chain=()))


def reporting_units(node: TaskNode) -> tuple[Task | Pipe, ...]:
	match node:
		case Task() | Pipe():
			return (node,)
		case Sequential(tasks=children) | Parallel(tasks=children):
			return tuple(unit for child in children for unit in reporting_units(child))
		case _:
			assert_never(node)


def unit_bounds(units: tuple[Task | Pipe, ...]) -> tuple[tuple[int, int], ...]:
	"""
	>>> unit_bounds((Task("a"), Pipe("b", "c"), Task("d")))
	((0, 1), (1, 3), (3, 4))
	"""
	return tuple(pairwise(accumulate(map(leaf_count, units), initial=0)))


def leaf_count(unit: Task | Pipe) -> int:
	match unit:
		case Task():
			return 1
		case Pipe(tasks=tasks):
			return len(tasks)
		case _:
			assert_never(unit)


def subtree_leaf_indices(task: TaskNode, index_map: dict[int, int]) -> tuple[int, ...]:
	match task:
		case Task():
			return (index_map[id(task)],)
		case Sequential(tasks=tasks) | Parallel(tasks=tasks) | Pipe(tasks=tasks):
			return tuple(i for child in tasks for i in subtree_leaf_indices(child, index_map))
		case _:
			assert_never(task)
