"""Regression tests for the answer relevance gate.

Live failures this pins:
  - "Banque Misr" / "CIB" answered from NBE pages (the index is NBE-only).
  - "hamada cash" answered from any page containing the word "cash".
  - Off-topic hybrid/traditional queries surfacing unrelated page lists.
"""

from __future__ import annotations

import asyncio

import pytest

from ingestion.embedding.vector_store import RetrievedChunk
from ingestion.lexical.bm25_index import IndexedChunk
from services.rag.relevance_gate import assess_evidence, mentioned_other_bank
from services.search_service.hybrid_pages import HybridPageSearchService
from services.search_service.traditional import TraditionalSearchService
from shared.config import settings


def _chunk(cid: str, title: str, text: str, score: float = 0.9) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=cid,
        document_id=f"d-{cid}",
        title=title,
        url=f"https://www.nbe.com.eg/EN/{cid}",
        language="en",
        text=text,
        score=score,
        doc_type="product",
        category="products",
    )


def _nbe_cash_pool() -> list[RetrievedChunk]:
    return [
        _chunk(
            "cash1",
            "National Bank of Egypt - Cash Services",
            "Cash withdrawal and cash deposit services are available at branches.",
            0.81,
        ),
        _chunk(
            "cash2",
            "National Bank of Egypt - Fees",
            "Cash withdrawal fees apply outside the bank's network.",
            0.62,
        ),
    ]


# ---------------------------------------------------------------------------
# Other banks — the index can never answer these
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "query",
    ["Banque Misr", "CIB credit card", "QNB rates", "بنك مصر", "البنك التجاري الدولي"],
)
def test_other_bank_queries_are_rejected(query: str) -> None:
    verdict = assess_evidence(query, _nbe_cash_pool())
    assert verdict.relevant is False
    assert verdict.reason == "out_of_scope_bank"
    assert verdict.abstention_reason == "out_of_scope_bank"
    assert verdict.other_bank


def test_other_bank_marker_needs_a_whole_word() -> None:
    # "cib" inside another word must not trigger the bank rule.
    assert mentioned_other_bank("cibersecurity basics") is None
    assert mentioned_other_bank("CIB") == "cib"


def test_nbe_queries_are_not_mistaken_for_other_banks() -> None:
    assert mentioned_other_bank("NBE platinum card") is None
    assert mentioned_other_bank("البنك الأهلي المصري بطاقات") is None


# ---------------------------------------------------------------------------
# Nonsense entities that share one generic word
# ---------------------------------------------------------------------------


def test_hamada_cash_is_rejected() -> None:
    verdict = assess_evidence("hamada cash", _nbe_cash_pool())
    assert verdict.relevant is False
    assert verdict.reason == "low_term_coverage"
    assert "hamada" in verdict.missing


def test_evidence_anywhere_in_the_pool_counts() -> None:
    """Rank is noisy (a typo query ranked an unrelated page first); the query's
    topic words existing in the retrieved evidence is what matters."""
    pool = [
        _chunk("loans", "National Bank of Egypt - Loans", "Personal loan offers.", 0.9),
        _chunk("cert", "National Bank of Egypt - Platinum Certificate", "Platinum certificate.", 0.8),
    ]
    verdict = assess_evidence("platinum certificate", pool)
    assert verdict.relevant is True
    assert verdict.coverage == 1.0


# ---------------------------------------------------------------------------
# Real queries must keep answering
# ---------------------------------------------------------------------------


def test_on_topic_english_query_passes() -> None:
    verdict = assess_evidence("cash withdrawal fees", _nbe_cash_pool())
    assert verdict.relevant is True
    assert verdict.coverage == 1.0


def test_filler_and_site_words_do_not_count_as_topic() -> None:
    # No topic terms at all → the retrieval layers handle the query.
    assert assess_evidence("what is the national bank of egypt", _nbe_cash_pool()).relevant


def test_arabic_inflection_is_tolerated() -> None:
    pool = [
        RetrievedChunk(
            chunk_id="ar1",
            document_id="d-ar1",
            title="البنك الأهلى المصرى - بطاقة ائتمان",
            url="https://www.nbe.com.eg/AR/Cards",
            language="ar",
            text="بطاقة ائتمان فيزا كلاسيك بمزايا متعددة.",
            score=0.8,
        )
    ]
    verdict = assess_evidence("بطاقات ائتمان", pool)
    assert verdict.relevant is True


def test_typo_and_action_verb_still_answer() -> None:
    """Live query "ازاي اعمل بظاقه بنكية" (how do I make a bank card) was
    rejected: "اعمل" names the action, not the page, and "بظاقه" is a typo of
    "بطاقة" — neither may look like an unsupported topic."""
    pool = [
        RetrievedChunk(
            chunk_id="card",
            document_id="d-card",
            title="البنك الأهلى المصرى - بطاقة ائتمان",
            url="https://www.nbe.com.eg/AR/Cards",
            language="ar",
            text="بطاقة ائتمان بنكية فيزا كلاسيك يمكن إصدارها من أي فرع.",
            score=0.8,
        )
    ]
    assert assess_evidence("ازاي اعمل بظاقه بنكيه", pool).relevant is True


def test_english_typo_is_tolerated() -> None:
    pool = [_chunk("c", "National Bank of Egypt - Certificates", "Certificate rates table.")]
    assert assess_evidence("certifcate rates", pool).relevant is True


def test_mixed_script_query_matches_its_own_page() -> None:
    pool = [
        _chunk(
            "points",
            "National Bank of Egypt - Al Ahly Points",
            "Al Ahly Points rewards customers with redeemable points.",
        )
    ]
    assert assess_evidence("معلومات عن AlAhly points", pool).relevant is True


def test_gate_can_be_disabled(monkeypatch) -> None:
    monkeypatch.setattr(settings, "answer_relevance_gate_enabled", False)
    verdict = assess_evidence("hamada cash", _nbe_cash_pool())
    assert verdict.relevant is True


# ---------------------------------------------------------------------------
# Pipelines: off-topic queries abstain and withhold the unrelated page list
# ---------------------------------------------------------------------------


class _FakeStore:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self._chunks = chunks

    def query(self, query_text, top_k, *, language=None, doc_types=None):  # noqa: ANN001
        return list(self._chunks)[:top_k]


class _PassThroughReranker:
    def rerank(self, query_text, chunks, top_k=None):  # noqa: ANN001
        return list(chunks)[: top_k or len(chunks)]


class _RecordingLLM:
    def __init__(self) -> None:
        self.calls = 0

    async def generate_answer(self, query, context, language):  # noqa: ANN001
        self.calls += 1
        return "### Answer\n\nsomething", 0.78


def test_hybrid_off_topic_query_gets_no_answer_and_no_pages() -> None:
    llm = _RecordingLLM()
    service = HybridPageSearchService(
        vector_store=_FakeStore(_nbe_cash_pool()),
        bm25_disabled=True,
        reranker=_PassThroughReranker(),
        llm_service=llm,
    )
    outcome = asyncio.run(service.search_with_answer("hamada cash", "en", limit=5))
    assert outcome.answer is None
    assert outcome.citations == []
    assert outcome.results == []
    assert outcome.total == 0
    assert outcome.relevance_rejected is True
    assert outcome.abstention_reason == "off_topic_query"
    assert outcome.generation_error is False
    assert llm.calls == 0


def test_hybrid_other_bank_query_gets_no_answer() -> None:
    llm = _RecordingLLM()
    service = HybridPageSearchService(
        vector_store=_FakeStore(_nbe_cash_pool()),
        bm25_disabled=True,
        reranker=_PassThroughReranker(),
        llm_service=llm,
    )
    outcome = asyncio.run(service.search_with_answer("Banque Misr", "en", limit=5))
    assert outcome.answer is None
    assert outcome.results == []
    assert outcome.abstention_reason == "out_of_scope_bank"
    assert llm.calls == 0


class _FakeBM25:
    def __init__(self, chunks: list[IndexedChunk]) -> None:
        self._chunks = chunks
        self.size = len(chunks)

    def query(self, query_text, language, top_k=50, *, doc_types=None):  # noqa: ANN001
        return [(chunk, 9.0) for chunk in self._chunks][:top_k]

    def chunks(self) -> list[IndexedChunk]:
        return list(self._chunks)


def _indexed(cid: str, title: str, text: str) -> IndexedChunk:
    return IndexedChunk(
        chunk_id=cid,
        document_id=f"d-{cid}",
        title=title,
        url=f"https://www.nbe.com.eg/EN/{cid}",
        language="en",
        text=text,
        doc_type="product",
        category="products",
        is_stub=False,
        canonical_url_slug="",
    )


def test_traditional_off_topic_query_returns_no_pages() -> None:
    index = _FakeBM25(
        [_indexed("cash", "National Bank of Egypt - Cash Services", "Cash deposit services.")]
    )
    outcome = TraditionalSearchService(bm25_index=index).search("hamada cash", "en", limit=5)
    assert outcome.results == []
    assert outcome.total == 0
    assert outcome.relevance_rejected is True
    assert outcome.abstention_reason == "off_topic_query"


def test_traditional_on_topic_query_still_returns_pages() -> None:
    index = _FakeBM25(
        [_indexed("cash", "National Bank of Egypt - Cash Services", "Cash deposit services.")]
    )
    outcome = TraditionalSearchService(bm25_index=index).search("cash deposit", "en", limit=5)
    assert outcome.results
    assert outcome.relevance_rejected is False
