"""Plan S67 (D156): the medical check matches plurals, and the "not medical advice"
note also covers everyday health words and answers whose sources were all dropped.

``is_medical_query`` chooses the biomedical route; ``needs_medical_note`` gives an
Evidence answer the note. Every routed question gets the note; a health word gives
the note without moving a biology or chemistry question off its sources. The
pipeline adds the note's warning to the full and to the empty bundle, and the
worker puts the note in the prompt of an Evidence turn that kept no source. The
texts are made up.
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import workers.llm_worker as llm_worker  # noqa: E402
from core.database import DatabaseManager  # noqa: E402
from core.knowledge.pipeline_scientific import (  # noqa: E402
    WARNING_MEDICAL_DISCLAIMER,
    ScientificEvidencePipeline,
)
from core.knowledge.ranking.rerank import set_reranker_scorer_for_tests  # noqa: E402
from core.knowledge.retrieval_profiles import get_profile_spec  # noqa: E402
from core.knowledge.scientific_adapters import apply_scientific_adapter_policy  # noqa: E402
from core.knowledge.scientific_discipline import (  # noqa: E402
    detect_scientific_discipline,
    is_medical_query,
    needs_medical_note,
)
from core.knowledge.source_preferences import get_effective_enabled_adapters  # noqa: E402
from core.knowledge.types import (  # noqa: E402
    SERVICE_SCIENTIFIC_EVIDENCE,
    RetrievalBudget,
    RetrievalContext,
    WebRetrievalOutcome,
)
from core.memory_filters import SCIENTIFIC_MEDICAL_DISCLAIMER_SUFFIX  # noqa: E402
from rag.store import DocumentStore  # noqa: E402
from tools.eval_instructions.runner import Bench, StubEngine  # noqa: E402


def _route(question: str) -> tuple[str, ...]:
    enabled = get_effective_enabled_adapters(SERVICE_SCIENTIFIC_EVIDENCE, stored_preferences={})
    return apply_scientific_adapter_policy(enabled, query=question)


# ------------------------------------------------------------------ the checks


@pytest.mark.parametrize(
    "question",
    [
        "Does peppermint tea help patients with insomnia?",
        "Are the newer treatments for gout any better?",
        "Which therapies shorten a cold?",
        "How do vaccines reach remote villages?",
        "What did the trials of the new eye drops show?",
        "Do infections spread faster in crowded hospitals?",
        "Which diagnoses are most often missed in children?",
    ],
)
def test_a_plural_takes_the_biomedical_route(question: str) -> None:
    assert is_medical_query(question)
    assert detect_scientific_discipline(question).discipline == "biomedical"
    assert needs_medical_note(question)
    route = _route(question)
    assert route[0] == "pubmed"
    assert "crossref" not in route  # D135: no Crossref on the biomedical route


def test_the_singular_still_counts() -> None:
    assert is_medical_query("Is this drug safe to take with coffee?")
    assert is_medical_query("What does the hospital do with old records?")


@pytest.mark.parametrize(
    "question",
    [
        "Can peppermint tea make heartburn worse?",
        "Does vitamin D help with tiredness in winter?",
        "How long does a headache from a cold usually last?",
        "What causes growing pains in children?",
        "Is a fever of 38 degrees a reason to stay home?",
        "Should I see a doctor about a sprained wrist?",
        "Can you get the flu twice in one winter?",
        "Do blood pressure cuffs on the wrist read high?",
    ],
)
def test_a_health_word_gives_the_note_and_keeps_the_route(question: str) -> None:
    assert needs_medical_note(question)
    assert not is_medical_query(question)
    assert detect_scientific_discipline(question).discipline != "biomedical"


def test_a_health_word_leaves_biology_and_chemistry_their_sources() -> None:
    biology = "How do antibiotics change the gut microbiome?"
    assert needs_medical_note(biology)
    assert detect_scientific_discipline(biology).discipline == "biology"
    assert _route(biology)[:2] == ("pubmed", "biorxiv")
    chemistry = "How does aspirin bind to cyclooxygenase?"
    assert needs_medical_note(chemistry)
    assert detect_scientific_discipline(chemistry).discipline == "chemistry"
    assert _route(chemistry)[0] == "pubchem"


@pytest.mark.parametrize(
    "question",
    [
        "How does a heat pump work?",
        "Which paint finish suits a damp bathroom?",
        "How does brake fluid absorb water?",
        "Does the paper have supplementary material?",
        "What influenced the design of the bridge?",
        "Who painted the chapel ceiling?",
        "Which wines come from northern Spain?",
        "",
    ],
)
def test_whole_words_only(question: str) -> None:
    assert not needs_medical_note(question)
    assert not is_medical_query(question)


@pytest.mark.parametrize(
    "question",
    [
        "ACE inhibitors in heart failure",
        "Is semaglutide better than placebo?",
        "Do statins cut cardiovascular deaths?",
        "Does peppermint tea help patients with insomnia?",
    ],
)
def test_every_routed_question_gets_the_note(question: str) -> None:
    assert is_medical_query(question)
    assert needs_medical_note(question)


# ------------------------------------------------------------------ the pipeline


def _row(title: str, adapter: str) -> dict:
    return {
        "title": title,
        "snippet": title,
        "full_text": title,
        "url": f"https://example.test/{adapter}/{abs(hash(title)) % 10_000}",
        "_adapter": adapter,
        "document_type": "journal_abstract",
    }


def _search(max_results: int = 3, **_options) -> list[dict]:
    return [_row(f"A study of tea and digestion {i}", "openalex") for i in range(max_results)]


def _pipeline_bundle(question: str, *, score: float):
    """The real pipeline on made-up rows; ``score`` keeps (5) or drops (-10) every row."""
    set_reranker_scorer_for_tests(lambda _q, texts: [score for _ in texts])
    try:
        with patch(
            "core.knowledge.pipeline_scientific.resolve_service_adapters", return_value=("openalex",)
        ), patch(
            "core.knowledge.adapters.registry.SEARCH_FUNCTIONS",
            {"openalex": lambda q, max_results=3, **o: _search(max_results)},
        ), patch(
            "core.knowledge.pipeline_scientific.get_profile_spec", return_value=get_profile_spec("balanced")
        ), patch("core.knowledge.pipeline_scientific.get_cached_rows", return_value=None), patch(
            "core.knowledge.pipeline_scientific.set_cached_rows"
        ):
            bundle, diag, _raw = ScientificEvidencePipeline().run(
                RetrievalContext(query=question, semantic_query=question, budget=RetrievalBudget(max_results=3))
            )
    finally:
        set_reranker_scorer_for_tests(None)
    return bundle, diag


def test_the_note_on_a_bundle_with_sources() -> None:
    bundle, _diag = _pipeline_bundle("Can peppermint tea make heartburn worse?", score=5.0)
    assert bundle.sources
    assert WARNING_MEDICAL_DISCLAIMER in bundle.warnings


@pytest.mark.parametrize(
    "question",
    [
        "Can peppermint tea make heartburn worse?",
        "Does peppermint tea help patients with insomnia?",
        "Do statins cut cardiovascular deaths?",  # medical before S67 too: only the empty bundle changed
    ],
)
def test_the_note_when_every_source_is_dropped(question: str) -> None:
    bundle, diag = _pipeline_bundle(question, score=-10.0)
    assert not bundle.sources
    assert bundle.sufficiency == "insufficient"
    assert diag["scientific_relevance_dropped"] == 3
    assert WARNING_MEDICAL_DISCLAIMER in bundle.warnings


def test_no_note_for_another_subject() -> None:
    for score in (5.0, -10.0):
        bundle, _diag = _pipeline_bundle("How does a heat pump work in winter?", score=score)
        assert WARNING_MEDICAL_DISCLAIMER not in bundle.warnings, score


# ------------------------------------------------------------------ the worker's turn

_DIM = 8


class _Embedder:
    vector_dim = expected_vector_dim = _DIM
    active_mode_id = None

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.tile(np.eye(1, _DIM, dtype=np.float32), (len(texts), 1))

    embed_queries = embed

    def embed_query(self, _text: str) -> np.ndarray:
        return np.eye(1, _DIM, dtype=np.float32)[0]


@pytest.fixture(scope="module")
def bench(_qube_app, tmp_path_factory) -> Bench:
    folder = tmp_path_factory.mktemp("s67")
    store = DocumentStore(folder / "lance", expected_vector_dim=_DIM, quiet=True)
    return Bench(StubEngine("system_ok"), embedder=_Embedder(), store=store,
                 db=DatabaseManager(str(folder / "chats.db")), prompt_date=None)


def _evidence_turn(bench: Bench, question: str) -> tuple[dict, list[dict]]:
    """A real worker turn on @evidence whose search kept no source (the pipeline's own empty bundle)."""
    bundle, diag = _pipeline_bundle(question, score=-10.0)
    outcome = WebRetrievalOutcome(
        web_results=None,
        web_results_raw_for_audit=[],
        web_results_kept_for_audit=None,
        relevance_diag=diag,
        skip_enrichment=True,
        bundle=bundle,
        latency_ms=0.0,
    )
    worker, seen = bench.worker, {}
    real_blocks = llm_worker.build_prompt_blocks

    def blocks(**arguments):
        seen.update(arguments)
        return real_blocks(**arguments)

    worker.set_sticky_knowledge_tool("evidence")
    try:
        with (
            patch.object(llm_worker, "build_prompt_blocks", blocks),
            patch.object(llm_worker, "run_web_retrieval", lambda **_k: outcome),
            patch.object(llm_worker, "rag_search", lambda *_a, **_k: {"llm_context": "", "sources": [], "sufficiency": "insufficient"}),
            patch.object(llm_worker, "memory_search", lambda *_a, **_k: {"llm_context": "", "sources": []}),
            patch.object(worker, "USE_COGNITIVE_ROUTER", False),
            patch.object(worker, "mcp_rag_enabled", True),
            patch.object(worker, "mcp_internet_enabled", True),
        ):
            session = bench.db.create_session(title="s67")
            worker.generate_response(question, session)
    finally:
        worker.set_sticky_knowledge_tool(None)
    return seen, bench.engine.requests[-1]["messages"]


def test_an_evidence_turn_that_kept_no_source_still_gets_the_note(bench: Bench) -> None:
    seen, messages = _evidence_turn(bench, "Can peppermint tea make heartburn worse?")
    assert seen["knowledge_service"] == SERVICE_SCIENTIFIC_EVIDENCE
    assert seen["retrieval_insufficient"] is True
    assert seen["scientific_medical_disclaimer"] is True
    system = messages[0]["content"]
    assert SCIENTIFIC_MEDICAL_DISCLAIMER_SUFFIX.strip() in system


def test_an_evidence_turn_on_another_subject_gets_no_note(bench: Bench) -> None:
    seen, messages = _evidence_turn(bench, "How does a heat pump work in winter?")
    assert seen["retrieval_insufficient"] is True
    assert seen["scientific_medical_disclaimer"] is False
    assert "not medical advice" not in messages[0]["content"]
