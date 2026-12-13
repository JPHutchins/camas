# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

"""Every top-level `<details>` sits between horizontal rules, the way the table of contents does."""

from __future__ import annotations

from typing import TYPE_CHECKING

from docs.readme import main

if TYPE_CHECKING:
	from collections.abc import Callable
	from pathlib import Path


def rendered(project: Path) -> list[str]:
	assert main([]) == 0
	return (project / "README.md").read_text(encoding="utf-8").split("\n")[1:]


def test_a_details_block_gets_a_rule_on_each_side(
	project: Path, template: Callable[[str], None]
) -> None:
	template("Intro.\n\n<details><summary>More</summary>\n\nBody.\n\n</details>\n\nOutro.")
	assert rendered(project) == [
		"Intro.",
		"",
		"<hr>",
		"<details><summary>More</summary>",
		"",
		"Body.",
		"",
		"</details>",
		"<hr>",
		"",
		"Outro.",
	]


def test_neighbouring_blocks_share_one_rule(project: Path, template: Callable[[str], None]) -> None:
	template(
		"<details><summary>A</summary>\n\n</details>\n\n<details><summary>B</summary>\n\n</details>"
	)
	assert rendered(project) == [
		"<hr>",
		"<details><summary>A</summary>",
		"",
		"</details>",
		"<hr>",
		"",
		"<details><summary>B</summary>",
		"",
		"</details>",
		"<hr>",
	]


def test_a_rule_already_in_the_template_is_not_doubled(
	project: Path, template: Callable[[str], None]
) -> None:
	template("<hr>\n<details><summary>A</summary>\n\n</details>\n<hr>\n\nText.")
	assert rendered(project) == [
		"<hr>",
		"<details><summary>A</summary>",
		"",
		"</details>",
		"<hr>",
		"",
		"Text.",
	]


def test_only_the_outermost_block_of_a_nest_is_ruled(
	project: Path, template: Callable[[str], None]
) -> None:
	template(
		"<details>\n<summary>Outer</summary>\n\n<details><summary>Inner</summary>\n\n</details>\n\n</details>"
	)
	assert rendered(project) == [
		"<hr>",
		"<details>",
		"<summary>Outer</summary>",
		"",
		"<details><summary>Inner</summary>",
		"",
		"</details>",
		"",
		"</details>",
		"<hr>",
	]


def test_details_inside_a_code_fence_are_left_alone(
	project: Path, template: Callable[[str], None]
) -> None:
	template("```html\n<details><summary>A</summary>\n</details>\n```")
	assert rendered(project) == ["```html", "<details><summary>A</summary>", "</details>", "```"]
