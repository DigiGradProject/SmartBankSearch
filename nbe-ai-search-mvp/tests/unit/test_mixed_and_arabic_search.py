"""Regression tests for Arabic and mixed Arabic/English search.

Three live failures this pins:
  - Arabic hybrid queries abstained with NO answer and NO sources while the
    correct page sat at rank 1: the cross-encoder calibrates Arabic pairs far
    below English ones (0.1-0.3 vs 0.8-1.0), so the absolute
    `citation_min_score` floor dropped every citation.
  - A mixed query ("معلومات عن AlAhly points") dropped the correct English page
    as "off topic": the guard compared Arabic-only query terms with its body.
  - Mixed queries searched ONE language partition, so "AlAhly points" was
    dropped from an Arabic-detected query and only unrelated pages came back.
"""

from __future__ import annotations

from dataclasses import replace

from ingestion.embedding.vector_store import RetrievedChunk
from ingestion.lexical.bm25_index import IndexedChunk
from services.context_builder.builder import ContextBuilder, _is_offtopic_head
from services.llm_service.llm import LLMService
from services.search_service.hybrid_pages import HybridPageSearchService
from services.search_service.keyword_rank import has_topic_token, split_mixed_query
from services.search_service.traditional import TraditionalSearchService
from shared.config import settings

POINTS_EN_URL = (
    "https://www.nbe.com.eg/NBE/E/#/EN/ProductDetails"
    '?inParams={"CategoryID":"AlAhlyPoints"}'
)
POINTS_AR_URL = (
    "https://www.nbe.com.eg/NBE/E/#/AR/ProductDetails"
    '?inParams={"CategoryID":"AlAhlyPoints"}'
)
WORLD_URL = (
    "https://www.nbe.com.eg/NBE/E/#/EN/ProductDetails"
    '?inParams={"CategoryID":"World"}'
)
MIXED_QUERY = "معلومات عن AlAhly points"
ARABIC_QUERY = "عايز أعرف معلومات عن نقاط الأهلي"


def _chunk(cid, title, url, language, text, score, category="products") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=cid,
        document_id=f"d-{cid}",
        title=title,
        url=url,
        language=language,
        text=text,
        score=score,
        doc_type="product",
        category=category,
    )


# ---------------------------------------------------------------------------
# Citation floor calibration
# ---------------------------------------------------------------------------


def test_arabic_citations_survive_low_cross_encoder_scores() -> None:
    """Live Arabic pool: 0.306 for the right page, 0.108 for a sibling — all
    below `citation_min_score` (0.45), which used to mean zero citations and
    therefore no grounded answer."""
    points = _chunk(
        "a1",
        "البنك الأهلى المصرى - الاهلى بوينتس",
        POINTS_AR_URL,
        "ar",
        "برنامج الأهلي بوينتس يمنح العميل نقاطاً عند استخدام خدمات البنك "
        "ويمكن استبدال النقاط برسوم أو مشتريات أو عروض.",
        0.306,
    )
    sibling = _chunk(
        "a2",
        "البنك الأهلى المصرى - بطاقة ائتمان ماستركارد",
        "https://www.nbe.com.eg/NBE/E/#/AR/ProductDetails?inParams=%7B%22CategoryID%22%3A%22Cards%22%7D",
        "ar",
        "بطاقة ائتمان ماستركارد بمزايا متعددة.",
        0.108,
    )
    assert points.score < settings.citation_min_score

    citations = ContextBuilder()._select_citations(ARABIC_QUERY, [points, sibling])
    assert citations, "Arabic evidence must be citable below the English floor"
    assert citations[0].url == POINTS_AR_URL


def test_low_pool_outside_the_relative_band_is_still_skipped() -> None:
    """The relative floor must not cite far-below evidence."""
    points = _chunk(
        "b1", "البنك الأهلى المصرى - الاهلى بوينتس", POINTS_AR_URL, "ar",
        "برنامج الأهلي بوينتس يمنح العميل نقاطاً عند استخدام خدمات البنك.", 0.306,
    )
    noise = _chunk(
        "b2", "البنك الأهلى المصرى - العروض الشهرية",
        "https://www.nbe.com.eg/NBE/E/#/AR/Offers", "ar",
        "عروض شهرية على بطاقات الائتمان.", 0.05,
    )
    citations = ContextBuilder()._select_citations(ARABIC_QUERY, [points, noise])
    assert [c.url for c in citations] == [POINTS_AR_URL]


# ---------------------------------------------------------------------------
# Off-topic guard on mixed-script queries
# ---------------------------------------------------------------------------


def _mixed_pool() -> list[RetrievedChunk]:
    return [
        _chunk(
            "c1", "National Bank of Egypt - Al Ahly Points", POINTS_EN_URL, "en",
            "Al Ahly Points is a loyalty programme: earn points on banking "
            "services and redeem them against fees, purchases and offers.",
            1.31,
        ),
        _chunk(
            "c2", "National Bank of Egypt - Al Ahly Points", POINTS_EN_URL, "en",
            "Points are credited monthly and expire after two years.",
            0.957,
        ),
        _chunk(
            "c3", "National Bank of Egypt - World", WORLD_URL, "en",
            "The World credit card offers travel benefits and lounge access.",
            0.832,
            category="cards",
        ),
    ]


def test_english_page_is_not_offtopic_for_mixed_query() -> None:
    pool = _mixed_pool()
    assert not _is_offtopic_head(MIXED_QUERY, pool[0])


def test_mixed_query_cites_the_english_page_it_names() -> None:
    citations = ContextBuilder()._select_citations(MIXED_QUERY, _mixed_pool())
    assert citations, "the named page must be cited"
    assert citations[0].url == POINTS_EN_URL


# ---------------------------------------------------------------------------
# Mixed-script query splitting
# ---------------------------------------------------------------------------


def test_split_mixed_query_keeps_both_scripts() -> None:
    parts = split_mixed_query(MIXED_QUERY)
    assert set(parts) == {"ar", "en"}
    assert "معلومات" in parts["ar"]
    assert parts["en"] == "al ahly points"


def test_split_mixed_query_is_empty_for_single_script() -> None:
    assert split_mixed_query("i need information about AlAhly points") == {}
    assert split_mixed_query("معلومات عن نقاط الاهلي") == {}


def test_filler_only_script_part_has_no_topic_token() -> None:
    """"عايز اعرف معلومات عن" cannot name anything lexically; "نقاط الأهلي" can."""
    assert not has_topic_token("عايز اعرف معلومات عن", "ar")
    assert has_topic_token("نقاط الأهلي", "ar")
    assert not has_topic_token("i need information about", "en")
    assert has_topic_token("al ahly points", "en")


# ---------------------------------------------------------------------------
# Both language partitions must be searched
# ---------------------------------------------------------------------------


def _indexed(cid: str, title: str, url: str, language: str, text: str) -> IndexedChunk:
    return IndexedChunk(
        chunk_id=cid, document_id=f"d-{cid}", title=title, url=url,
        language=language, text=text, doc_type="product", category="products",
        is_stub=False, canonical_url_slug="",
    )


class _LanguageBM25:
    """Returns per-language hits and records the languages that were queried."""

    def __init__(self, by_language: dict[str, list[tuple[IndexedChunk, float]]]) -> None:
        self.by_language = by_language
        self.size = 1
        self.queried: list[str] = []

    def query(self, query_text, language, top_k=50, *, doc_types=None):  # noqa: ANN001
        self.queried.append(language)
        return list(self.by_language.get(language, []))[:top_k]

    def to_retrieved_chunk(self, chunk: IndexedChunk, score: float) -> RetrievedChunk:
        return RetrievedChunk(
            chunk_id=chunk.chunk_id, document_id=chunk.document_id, title=chunk.title,
            url=chunk.url, language=chunk.language, text=chunk.text, score=score,
            doc_type=chunk.doc_type, category=chunk.category, is_stub=chunk.is_stub,
            canonical_url_slug=chunk.canonical_url_slug,
        )

    def chunks(self) -> list[IndexedChunk]:
        return [chunk for hits in self.by_language.values() for chunk, _ in hits]


class _LanguageVectorStore:
    def __init__(self, by_language: dict[str, list[RetrievedChunk]]) -> None:
        self.by_language = by_language
        self.languages: list[str | None] = []

    def query(self, query_text, top_k, *, language=None, doc_types=None):  # noqa: ANN001
        self.languages.append(language)
        return list(self.by_language.get(language or "", []))[:top_k]


class _PassthroughReranker:
    def rerank(self, query_text, chunks, top_k=None):  # noqa: ANN001
        return list(chunks)[: top_k or len(chunks)]


def test_traditional_mixed_query_searches_both_languages() -> None:
    index = _LanguageBM25(
        {
            "en": [
                (_indexed("e1", "National Bank of Egypt - Al Ahly Points", POINTS_EN_URL, "en",
                          "Al Ahly Points rewards customers with redeemable points."), 9.0)
            ],
            "ar": [
                (_indexed("a1", "البنك الأهلى المصرى - الاهلى بوينتس", POINTS_AR_URL, "ar",
                          "برنامج الأهلى بوينتس يمنح العميل نقاطاً قابلة للاستبدال."), 8.0)
            ],
        }
    )
    outcome = TraditionalSearchService(bm25_index=index).search(
        "نقاط الأهلي AlAhly points", "en", limit=5
    )
    assert set(index.queried) == {"ar", "en"}
    urls = [result.url for result in outcome.results]
    assert urls[0] == POINTS_EN_URL, "the detected language's channel leads"
    assert POINTS_AR_URL in urls, "the other script's results must not be dropped"


def test_traditional_mixed_query_skips_filler_only_script_part() -> None:
    """Live failure: "عايز اعرف معلومات عن AlAhly points" led with investment
    certificates because the filler-only Arabic part matched "معلومات"."""
    noise_url = "https://www.nbe.com.eg/NBE/E/#/AR/Certificates"
    index = _LanguageBM25(
        {
            "en": [
                (_indexed("e1", "National Bank of Egypt - Al Ahly Points", POINTS_EN_URL, "en",
                          "Al Ahly Points rewards customers with redeemable points."), 9.0)
            ],
            "ar": [
                (_indexed("a1", "البنك الأهلى المصرى - شهادات الاستثمار", noise_url, "ar",
                          "شهادات استثمار لأجل ثلاث سنوات."), 20.0)
            ],
        }
    )
    outcome = TraditionalSearchService(bm25_index=index).search(
        "عايز اعرف معلومات عن AlAhly points", "ar", limit=5
    )
    assert index.queried == ["en"], "only the part with a topic word is searched"
    urls = [result.url for result in outcome.results]
    assert urls[0] == POINTS_EN_URL
    assert noise_url not in urls


def test_traditional_single_script_query_uses_one_language() -> None:
    # 5 pages so the other-language fill-in (Decision #3) does not run either.
    index = _LanguageBM25(
        {
            "en": [
                (_indexed(f"e{i}", f"National Bank of Egypt - Al Ahly Page {i}",
                          f"https://www.nbe.com.eg/NBE/E/#/EN/AlAhly{i}", "en",
                          "Al Ahly Points rewards customers."), 9.0 - i)
                for i in range(5)
            ]
        }
    )
    TraditionalSearchService(bm25_index=index).search("AlAhly points", "en", limit=5)
    assert index.queried == ["en"]


def test_hybrid_mixed_query_searches_both_languages() -> None:
    store = _LanguageVectorStore(
        {
            "en": [_chunk("e1", "National Bank of Egypt - Al Ahly Points", POINTS_EN_URL, "en",
                          "Al Ahly Points rewards customers with redeemable points.", 0.9)],
            "ar": [_chunk("a1", "البنك الأهلى المصرى - الاهلى بوينتس", POINTS_AR_URL, "ar",
                          "برنامج الأهلى بوينتس يمنح العميل نقاطاً.", 0.8)],
        }
    )
    index = _LanguageBM25({})
    service = HybridPageSearchService(
        vector_store=store, bm25_index=index, reranker=_PassthroughReranker()
    )
    outcome = service.search(MIXED_QUERY, "en", limit=5)
    assert set(store.languages) == {"en", "ar"}
    urls = [result.url for result in outcome.results]
    assert POINTS_EN_URL in urls and POINTS_AR_URL in urls


def test_hybrid_mixed_query_skips_filler_only_lexical_channel() -> None:
    """Dense still searches both partitions (it embeds the whole query); the
    lexical channel of a filler-only part is skipped."""
    store = _LanguageVectorStore(
        {
            "en": [_chunk("e1", "National Bank of Egypt - Al Ahly Points", POINTS_EN_URL, "en",
                          "Al Ahly Points rewards customers with redeemable points.", 0.9)],
            "ar": [_chunk("a1", "البنك الأهلى المصرى - الاهلى بوينتس", POINTS_AR_URL, "ar",
                          "برنامج الأهلى بوينتس يمنح العميل نقاطاً.", 0.8)],
        }
    )
    index = _LanguageBM25({})
    service = HybridPageSearchService(
        vector_store=store, bm25_index=index, reranker=_PassthroughReranker()
    )
    service.search("عايز اعرف معلومات عن AlAhly points", "ar", limit=5)
    assert set(store.languages) == {"ar", "en"}
    assert index.queried == ["en"]


def test_hybrid_single_script_query_uses_one_language() -> None:
    store = _LanguageVectorStore(
        {
            "en": [_chunk("e1", "National Bank of Egypt - Al Ahly Points", POINTS_EN_URL, "en",
                          "Al Ahly Points rewards customers.", 0.9)]
        }
    )
    service = HybridPageSearchService(
        vector_store=store,
        bm25_index=_LanguageBM25({}),
        reranker=_PassthroughReranker(),
    )
    service.search("AlAhly points", "en", limit=5)
    assert store.languages == ["en"]


# ---------------------------------------------------------------------------
# Extractive fallback on mixed evidence
# ---------------------------------------------------------------------------


def test_fallback_answers_mixed_query_from_english_page() -> None:
    """Arabic terms cannot match an English snippet — the fallback must also
    score the query's Latin terms instead of abstaining."""
    context = (
        "[1] National Bank of Egypt - Al Ahly Points\n"
        "Al Ahly Points is a loyalty programme: earn points and redeem them "
        "against fees, purchases and offers."
    )
    answer = LLMService()._fallback_answer("معلومات عن AlAhly points", context, "ar")
    assert answer and "Al Ahly Points" in answer


def test_fallback_still_abstains_without_topical_overlap() -> None:
    context = "[1] National Bank of Egypt - World\nTravel benefits and lounge access."
    assert LLMService()._fallback_answer("معلومات عن AlAhly points", context, "ar") is None


def test_relative_floor_setting_is_sane() -> None:
    assert 0.0 < settings.citation_relative_score_ratio < 1.0


def test_replaced_score_keeps_citations_stable() -> None:
    """Guard against a regression where the floor reads a stale top score."""
    pool = [replace(chunk, score=0.4) for chunk in _mixed_pool()]
    assert ContextBuilder()._select_citations(MIXED_QUERY, pool)
