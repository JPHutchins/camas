# SPDX-License-Identifier: MIT
# SPDX-FileCopyrightText: 2026 JP Hutchins

"""Finds a SARIF or JUnit document in a tool's output, and lists what failed in it."""

from __future__ import annotations

import json
import re
import sys
import xml.etree.ElementTree as ET
from itertools import accumulate
from typing import TYPE_CHECKING, Final, NamedTuple
from urllib.parse import unquote, urlsplit
from urllib.request import url2pathname

from pydantic import BaseModel, Field

if sys.version_info >= (3, 11):
	from typing import assert_never
else:  # pragma: no cover
	from typing_extensions import assert_never

if TYPE_CHECKING:
	from collections.abc import Iterable, Iterator

	from ..v0.task import OutputKind

ENTRY_CHARS: Final = 500
MESSAGE_LINES: Final = 5


class Report(NamedTuple):
	document: str
	around: str
	"""The text that isn't the document's."""
	headline: str
	failures: tuple[str, ...]


def read_report(kind: OutputKind, text: str) -> Report | None:
	match kind:
		case "sarif":
			return read_sarif(text)
		case "junit":
			return read_junit(text)
		case "rdjson" | "lsp" | "tap" | "raw":
			return None
		case _:
			assert_never(kind)


def short_list(report: Report, limit: int) -> str:
	r"""
	>>> report = Report("", "", "3 findings", ("a.py:1 E1 one", "b.py:2 E2 two", "c.py:3 E3 three"))
	>>> short_list(report, 53)
	'3 findings\na.py:1 E1 one\n2 more not listed'
	>>> short_list(report, 54).splitlines()[-1]
	'c.py:3 E3 three'
	>>> short_list(report, 38)
	'3 findings\na.py:1 E…\n2 more not listed'
	>>> short_list(report, 5)
	'3 fin'
	>>> short_list(Report("", "", "1 finding", ("a.py:1 E1 " + "x" * 90,)), 40)
	'1 finding\na.py:1 E1 x…'
	"""
	total: Final = len(report.failures)
	whole: Final = "\n".join((report.headline, *(clipped(e, ENTRY_CHARS) for e in report.failures)))
	if len(whole) <= limit:
		return whole
	room: Final = limit - len(report.headline) - len(f"\n{not_listed(total)}")
	entries: Final = tuple(clipped(e, max(min(ENTRY_CHARS, room - 1), 0)) for e in report.failures)
	shown: Final = sum(end <= room for end in accumulate(len(entry) + 1 for entry in entries))
	return "\n".join(
		(
			report.headline,
			*entries[:shown],
			*((not_listed(total - shown),) if shown < total else ()),
		)
	)[:limit]


def not_listed(count: int) -> str:
	return f"{count} more not listed"


def clipped(entry: str, chars: int) -> str:
	"""
	>>> clipped("abc", 3), clipped("abcd", 3), clipped("abcd", 0)
	('abc', 'ab…', '')
	"""
	return entry if len(entry) <= chars else f"{entry[: max(chars - 1, 0)]}…"[:chars]


_LINE_OPENING_BRACE_RE: Final = re.compile(r"^\{", re.MULTILINE)


def read_sarif(text: str) -> Report | None:
	r"""
	>>> report = read_sarif('warning: hm\n{"runs": [{"results": [{"ruleId": "E1", "message": {"text": "no"}}]}]}')
	>>> report.document, report.around, report.failures
	('{"runs": [{"results": [{"ruleId": "E1", "message": {"text": "no"}}]}]}', 'warning: hm\n', ('E1 no',))
	>>> read_sarif('{"runs": '), read_sarif('{"errors": []}'), read_sarif("error: bad config")
	(None, None, None)
	>>> read_sarif('{"runs": []}\n{"runs": []}') is None
	True
	"""
	first: Final = first_sarif(text)
	return first if first is not None and first_sarif(first.around) is None else None


def first_sarif(text: str) -> Report | None:
	return next(
		(
			report
			for start in brace_positions(text)
			if (report := sarif_at(text, start)) is not None
		),
		None,
	)


def brace_positions(text: str) -> Iterator[int]:
	first: Final = text.find("{")
	if first != -1:
		yield first
	yield from (
		found.start() for found in _LINE_OPENING_BRACE_RE.finditer(text) if found.start() != first
	)


def sarif_at(text: str, start: int) -> Report | None:
	try:
		parsed, end = json.JSONDecoder().raw_decode(text, start)
		log: Final = Sarif.model_validate(parsed)
	except (ValueError, RecursionError):
		return None
	failures: Final = tuple(
		sarif_entry(result) for run in log.runs for result in run.results or () if result.failed
	)
	return Report(
		text[start:end], text[:start] + text[end:], counted(len(failures), "finding"), failures
	)


def counted(count: int, noun: str) -> str:
	"""
	>>> counted(1, "finding"), counted(0, "test")
	('1 finding', '0 tests')
	"""
	return f"{count} {noun}{'' if count == 1 else 's'}"


class Message(BaseModel):
	text: str | None = None
	markdown: str | None = None
	id: str | None = None


class ArtifactLocation(BaseModel):
	uri: str | None = None


class Region(BaseModel):
	start_line: int | None = Field(default=None, alias="startLine")
	start_column: int | None = Field(default=None, alias="startColumn")


class PhysicalLocation(BaseModel):
	artifact: ArtifactLocation | None = Field(default=None, alias="artifactLocation")
	region: Region | None = None


class Location(BaseModel):
	physical: PhysicalLocation | None = Field(default=None, alias="physicalLocation")


class RuleReference(BaseModel):
	id: str | None = None


class Suppression(BaseModel):
	status: str | None = None


class SarifResult(BaseModel):
	rule_id: str | None = Field(default=None, alias="ruleId")
	rule: RuleReference | None = None
	kind: str = "fail"
	message: Message = Message()
	locations: tuple[Location, ...] | None = None
	suppressions: tuple[Suppression, ...] | None = None

	@property
	def failed(self) -> bool:
		"""
		>>> SarifResult().failed, SarifResult(kind="pass").failed
		(True, False)
		>>> SarifResult(suppressions=[{"kind": "inSource"}]).failed
		False
		>>> SarifResult(suppressions=[{"kind": "external", "status": "rejected"}]).failed
		True
		"""
		return self.kind not in {"pass", "notApplicable", "informational"} and not (
			self.suppressions
			and all(suppression.status in {None, "accepted"} for suppression in self.suppressions)
		)


class SarifRun(BaseModel):
	results: tuple[SarifResult, ...] | None = None


class Sarif(BaseModel):
	runs: tuple[SarifRun, ...]


def sarif_entry(result: SarifResult) -> str:
	r"""
	>>> sarif_entry(SarifResult(rule={"id": "E2"}, message={"markdown": "two\n lines"}))
	'E2 two lines'
	>>> sarif_entry(SarifResult(ruleId="E3", message={"id": "why"}, locations=[{}]))
	'E3 why'
	"""
	return " ".join(
		part
		for part in (
			position(result.locations[0]) if result.locations else None,
			result.rule_id or (result.rule.id if result.rule is not None else None),
			" ".join(
				(result.message.text or result.message.markdown or result.message.id or "").split()
			),
		)
		if part
	)


def position(location: Location) -> str | None:
	"""
	>>> region = {"startLine": 3, "startColumn": 7}
	>>> at = {"artifactLocation": {"uri": "src/a%20b.py"}, "region": region}
	>>> position(Location(physicalLocation=at))
	'src/a b.py:3:7'
	>>> position(Location(physicalLocation={"artifactLocation": {"uri": "a.py"}}))
	'a.py'
	>>> position(Location(physicalLocation={"region": region})) is None
	True
	"""
	physical: Final = location.physical
	if physical is None or physical.artifact is None or physical.artifact.uri is None:
		return None
	region: Final = physical.region or Region()
	return ":".join(
		(
			path_of(physical.artifact.uri),
			*(str(n) for n in (region.start_line, region.start_column) if n is not None),
		)
	)


def path_of(uri: str) -> str:
	"""
	>>> from pathlib import Path
	>>> file = Path("a b.py").absolute()
	>>> path_of(file.as_uri()) == str(file), path_of("a%20b.py")
	(True, 'a b.py')
	>>> path_of("file://[x/a.py"), path_of("file://host/a.py")
	('file://[x/a.py', 'file://host/a.py')
	"""
	if not uri.startswith("file://"):
		return unquote(uri)
	try:
		parts: Final = urlsplit(uri)
		return url2pathname(parts.path) if parts.netloc in {"", "localhost"} else uri
	except (ValueError, OSError):
		return uri


_JUNIT_START_RE: Final = re.compile(r"(?:<\?xml[^>]*\?>\s*)?<testsuites?\b")
_JUNIT_LINE_START_RE: Final = re.compile(rf"^{_JUNIT_START_RE.pattern}", re.MULTILINE)
_JUNIT_RE: Final = re.compile(
	r"(?:<\?xml[^>]*\?>\s*)?<(?:(testsuites?)\b.*</\1\s*>|testsuites?\b[^>]*/>)", re.DOTALL
)


def read_junit(text: str) -> Report | None:
	r"""
	>>> report = read_junit('hm <testsuite><testcase classname="t" name="a"/></testsuite> done')
	>>> report.document, report.around, report.headline
	('<testsuite><testcase classname="t" name="a"/></testsuite>', 'hm  done', '0 of 1 test failed')
	>>> read_junit("<testsuite/>").headline
	'0 of 0 tests failed'
	>>> read_junit("<testsuite><testcase></testsuite>"), read_junit("<html/>"), read_junit("Error")
	(None, None, None)
	>>> read_junit("<testsuites><testsuite></testsuite><testsuite><testca") is None
	True
	>>> read_junit("hint: <testsuite> expected\n<testsuite><testcase/></testsuite>").headline
	'0 of 1 test failed'
	>>> read_junit('<testsuites xmlns="urn:x"><testcase name="a"><error/></testcase></testsuites>').headline
	'1 of 1 test failed'
	>>> read_junit('<testsuite name="s"><error message="setup"/></testsuite>')[2:]
	('0 of 0 tests failed, 1 suite error', ('s\n  setup',))
	"""
	start: Final = _JUNIT_LINE_START_RE.search(text) or _JUNIT_START_RE.search(text)
	found: Final = _JUNIT_RE.match(text, start.start()) if start is not None else None
	if found is None:
		return None
	try:
		root: Final = ET.fromstring(found[0])
	except ET.ParseError:
		return None
	cases: Final = tuple(element for element in root.iter() if local_name(element) == "testcase")
	failed_cases: Final = junit_entries(cases)
	failed_suites: Final = junit_entries(
		element for element in root.iter() if local_name(element) in {"testsuite", "testsuites"}
	)
	return Report(
		found[0],
		text[: found.start()] + text[found.end() :],
		f"{len(failed_cases)} of {counted(len(cases), 'test')} failed"
		+ (f", {counted(len(failed_suites), 'suite error')}" if failed_suites else ""),
		(*failed_suites, *failed_cases),
	)


def local_name(element: ET.Element) -> str:
	return element.tag.rpartition("}")[2]


def junit_entries(elements: Iterable[ET.Element]) -> tuple[str, ...]:
	return tuple(
		junit_entry(element, problem)
		for element in elements
		if (problem := problem_of(element)) is not None
	)


def problem_of(element: ET.Element) -> ET.Element | None:
	return next((child for child in element if local_name(child) in {"failure", "error"}), None)


def junit_entry(case: ET.Element, problem: ET.Element) -> str:
	r"""
	>>> case = ET.fromstring('<testcase classname="t.m" name="x"><error>\n  boom\n</error></testcase>')
	>>> junit_entry(case, case[0])
	't.m::x\n    boom'
	>>> case = ET.fromstring('<testcase name="y"><failure message="bad&#10;worse"/></testcase>')
	>>> junit_entry(case, case[0])
	'y\n  bad\n  worse'
	"""
	message: Final = problem.get("message") or problem.text or ""
	return "\n".join(
		(
			"::".join(part for part in (case.get("classname"), case.get("name")) if part),
			*(
				f"  {line}"
				for line in tuple(filter(str.strip, message.splitlines()))[:MESSAGE_LINES]
			),
		)
	)
