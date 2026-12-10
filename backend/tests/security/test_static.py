"""Static checks on the source: rules that should never be broken by accident."""

from __future__ import annotations

import re
import sys
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[2] / "hadir"
SOURCES = sorted(PACKAGE.rglob("*.py"))
CONTEXTS = ("scheduling", "engagement", "risk", "oversight")

IMPORT_LINE = re.compile(r"^\s*(?:from|import)\s+([a-zA-Z_][\w.]*)", re.MULTILINE)


def imports_of(path: Path) -> set[str]:
    return set(IMPORT_LINE.findall(path.read_text(encoding="utf-8")))


def offenders(pattern: str, *, allow: tuple[str, ...] = ()) -> list[str]:
    """Paths are written with forward slashes on every system, Windows included."""
    regex = re.compile(pattern, re.MULTILINE)
    return [
        path.relative_to(PACKAGE).as_posix()
        for path in SOURCES
        if path.relative_to(PACKAGE).as_posix() not in allow
        and regex.search(path.read_text(encoding="utf-8"))
    ]


def test_there_are_sources_to_check():
    assert len(SOURCES) > 30


def test_nothing_loads_pickles_or_runs_strings_as_code():
    """Model files are data. No unsafe deserialisation anywhere."""
    assert offenders(r"^\s*(?:from|import)\s+(?:pickle|cPickle|marshal|shelve|dill|joblib)\b") == []
    assert offenders(r"\b(?:eval|exec)\s*\(") == []
    assert offenders(r"yaml\.load\s*\(") == []
    assert offenders(r"\b(?:os\.system|subprocess)\b") == []


def test_no_text_in_the_code_holds_a_long_dash():
    """The clinic's texts, the stub's replies and every tool's wording reach a patient as
    they are written here, so none of them is written with a long dash. The one module
    that takes long dashes out of a model's reply names them by number."""
    from hadir.engagement.domain.plain_text import LONG_DASHES

    texts = [
        path
        for path in sorted(PACKAGE.rglob("*"))
        if path.suffix in {".py", ".md", ".json", ".txt"}
    ]
    assert len(texts) > len(SOURCES)  # the prompts are read too
    found = [
        f"{path.relative_to(PACKAGE).as_posix()}:{number}"
        for path in texts
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if any(dash in line for dash in LONG_DASHES)
    ]
    assert found == []


def test_only_the_clock_module_reads_the_system_time():
    """Holds, offers and quiet hours must be testable, so time is injected."""
    reads_time = r"datetime\.now\s*\(|date\.today\s*\(|time\.time\s*\(|datetime\.utcnow\s*\("
    assert offenders(reads_time, allow=("shared/clock.py",)) == []


def test_only_the_model_adapter_can_reach_another_service():
    """One file opens outbound connections, so one file decides where a conversation goes."""
    clients = (
        r"langchain_openai|openai|langsmith|httpx|requests|aiohttp|urllib3|websockets"
        r"|urllib\.request|http\.client|socket|ssl|smtplib|ftplib"
    )
    adapter = ("agents/model.py",)
    assert offenders(rf"^\s*(?:from|import)\s+(?:{clients})\b", allow=adapter) == []
    assert offenders(r"^\s*from\s+(?:urllib|http)\s+import\b.*\b(?:request|client)\b") == []
    assert "langchain_openai" in imports_of(PACKAGE / adapter[0])  # the check can see an import


def test_the_agent_framework_stays_inside_the_llm_agent():
    """The pipeline, the gates and the guard run without the framework, and are tested that way."""
    uses_framework = r"^\s*(?:from|import)\s+(?:langgraph|langchain\w*)\b"
    assert offenders(uses_framework, allow=("agents/llm_agent.py", "agents/model.py")) == []


def test_sql_is_always_parameterised():
    """No SQL built from strings."""
    assert offenders(r"execute(?:many|script)?\(\s*f[\"']") == []
    assert offenders(r"execute(?:many)?\([^)]*(?:\.format\(|\"\s*%|'\s*%)") == []


def test_the_domain_depends_on_nothing_but_the_standard_library():
    """Rules must be testable without a framework or an LLM."""
    domain_files = [
        path
        for path in SOURCES
        if "domain" in path.relative_to(PACKAGE).parts
        or path.name == "domain.py"
        or path.parent.name == "shared"
    ]
    assert len(domain_files) > 12
    for path in domain_files:
        for module in imports_of(path):
            top_level = module.split(".")[0]
            assert top_level in sys.stdlib_module_names or top_level == "hadir", (path.name, module)


def test_the_domain_never_imports_application_or_infrastructure_code():
    for path in SOURCES:
        parts = path.relative_to(PACKAGE).parts
        if "domain" not in parts and path.name != "domain.py":
            continue
        for module in imports_of(path):
            assert ".application" not in module and ".infrastructure" not in module, (
                str(path.relative_to(PACKAGE)),
                module,
            )


def test_contexts_do_not_reach_into_each_others_storage():
    """Contexts talk through application services and events."""
    for path in SOURCES:
        parts = path.relative_to(PACKAGE).parts
        home = parts[0] if parts[0] in CONTEXTS else None
        for module in imports_of(path):
            for context in CONTEXTS:
                if context != home and module.startswith(f"hadir.{context}.infrastructure"):
                    raise AssertionError(f"{'/'.join(parts)} imports {module}")
