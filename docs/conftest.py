# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

"""Fixtures for the README's Python code fences, which pytest-markdown-docs runs as tests."""

from __future__ import annotations

from typing import Any

import pytest

import camas
from camas import Task


@pytest.hookimpl(optionalhook=True)
def pytest_markdown_docs_globals() -> dict[str, Any]:
	return {name: value for name, value in vars(camas).items() if not name.startswith("_")}


@pytest.fixture
def a() -> Task:
	return Task("a")


@pytest.fixture
def b() -> Task:
	return Task("b")


@pytest.fixture
def c() -> Task:
	return Task("c")
