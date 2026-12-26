"""The memory prompt's examples must be what Qube itself can read and would store.

They were once shown with doubled braces, left over from a format string. Very
small models copied those, and the facts in their replies were lost.
"""

import json
import re
from unittest.mock import MagicMock

import pytest

from workers.enrichment_worker import EnrichmentWorker

# "user: <what was said>" and the array that the prompt gives as the answer to it
_EXAMPLE = re.compile(r"^    user: ([^\n]+)\n  -> (\[\n.*?^  \])", re.MULTILINE | re.DOTALL)


@pytest.fixture
def worker():
    return EnrichmentWorker(
        llm=MagicMock(), embedder=MagicMock(), store=MagicMock(), db=MagicMock()
    )


def test_the_prompt_has_no_doubled_braces(worker):
    prompt = worker._build_extraction_system_prompt()
    assert "{{" not in prompt
    assert "}}" not in prompt


def test_qube_reads_and_accepts_its_own_examples(worker):
    examples = _EXAMPLE.findall(worker._build_extraction_system_prompt())
    assert len(examples) == 2
    for said, answer in examples:
        facts = worker._extract_json_facts(answer)
        assert len(facts) == 1, answer
        assert worker._validate_fact(facts[0], said) == (True, "ok")


def test_the_schema_names_the_fields_of_the_examples(worker):
    prompt = worker._build_extraction_system_prompt()
    schema = prompt.split("exactly this schema:")[1].split("NEGATIVE EXAMPLES")[0]
    assert re.fullmatch(r"\s*\[\s*\{[^{}]*\}\s*\]\s*", schema)
    fields = set(re.findall(r'^\s*"(\w+)":', schema, re.MULTILINE))
    for _said, answer in _EXAMPLE.findall(prompt):
        assert set(json.loads(answer)[0]) <= fields
