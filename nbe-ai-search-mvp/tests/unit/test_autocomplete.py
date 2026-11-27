from services.search_service.autocomplete import build_autocomplete


def test_autocomplete_popular_when_empty():
    suggestions = build_autocomplete("", "ar", limit=5)
    assert len(suggestions) == 5
    assert all(item.reason == "popular" for item in suggestions)


def test_autocomplete_prefix_match_arabic():
    suggestions = build_autocomplete("شهاد", "ar", limit=5)
    assert len(suggestions) >= 1
    assert any("شهاد" in item.label for item in suggestions)


def test_autocomplete_colloquial_arabic():
    suggestions = build_autocomplete("عايز", "ar", limit=5)
    assert len(suggestions) >= 1
    assert any("شهاد" in item.query or "حساب" in item.query for item in suggestions)


def test_short_arabic_prefix_still_suggests():
    """2-char Arabic input must not be misdetected as English (regression:
    autocomplete used a heuristic detector that required >=3 Arabic chars)."""
    from services.search_service.autocomplete import build_autocomplete

    suggestions = build_autocomplete("شه", "auto", limit=5, catalog_only=True)
    assert suggestions, "short Arabic prefix must return catalog suggestions"
    assert all(s.label for s in suggestions)


def test_traditional_mode_bm25_title_matches(monkeypatch):
    """catalog_only (traditional) mode must suggest real indexed page titles
    via the standalone BM25 index — no embedder, no vector store."""
    from ingestion.lexical.bm25_index import BM25Index, IndexedChunk

    from shared.schemas import ChunkRecord

    index = BM25Index()
    index.build([
        ChunkRecord(
            chunk_id="c1", document_id="d1", chunk_index=0, content_hash="h1",
            title="Auto Loan", url="https://nbe.com.eg/auto",
            language="en", text="Auto loan interest and eligibility", doc_type="page",
            category="", is_stub=False, canonical_url_slug="",
        ),
        ChunkRecord(
            chunk_id="c2", document_id="d2", chunk_index=1, content_hash="h2",
            title="بيانات الحساب", url="https://nbe.com.eg/accounts",
            language="ar", text="بيانات الحساب الجاري", doc_type="page",
            category="", is_stub=False, canonical_url_slug="",
        ),
    ])

    # get_bm25_index() is a process-wide singleton; patch it to return the
    # freshly-built test index so unit tests never load the real pickle.
    import services.search_service.autocomplete as ac
    monkeypatch.setattr(ac, "get_bm25_index", lambda: index)

    suggestions = ac.build_autocomplete("loan", "en", limit=5, catalog_only=True)
    assert any(s.reason == "bm25_title_match" and "Auto Loan" in s.label for s in suggestions)
    assert any(s.url == "https://nbe.com.eg/auto" for s in suggestions)

    # Arabic substring fallback: "حسا" tokenizes differently than the title
    # token "الحساب" but normalized-substring matching must still hit.
    ar_suggestions = ac.build_autocomplete("حسا", "ar", limit=5, catalog_only=True)
    assert any("حساب" in s.label for s in ar_suggestions)


def test_bm25_title_suggestions_strip_corporate_prefix(monkeypatch):
    """Suggestions feed the search box, so "National Bank of Egypt - Al Ahly
    points" should be trimmed to the meaningful part."""
    import services.search_service.autocomplete as ac

    assert ac._clean_title("National Bank of Egypt - Al Ahly points") == "Al Ahly points"
    assert ac._clean_title("البنك الأهلى المصرى - القروض") == "القروض"
    # Generic remainder keeps the full title so the page stays identifiable.
    assert ac._clean_title("National Bank of Egypt - Home") == "National Bank of Egypt - Home"
    assert ac._clean_title("Credit Cards") == "Credit Cards"


def test_bm25_title_spacing_alias_matches_compound_brand(monkeypatch):
    from ingestion.lexical.bm25_index import BM25Index
    from shared.schemas import ChunkRecord

    import services.search_service.autocomplete as ac

    index = BM25Index()
    index.build([
        ChunkRecord(
            chunk_id="c1", document_id="d1", chunk_index=0, content_hash="h1",
            title="Al Ahly points", url="https://nbe.com.eg/points",
            language="en", text="Al Ahly points loyalty program", doc_type="page",
            category="", is_stub=False, canonical_url_slug="",
        ),
    ])
    monkeypatch.setattr(ac, "get_bm25_index", lambda: index)

    suggestions = ac.build_autocomplete("alahly points", "en", limit=5, catalog_only=True)
    assert any(s.label == "Al Ahly points" for s in suggestions)


def test_bm25_title_matches_empty_index_returns_nothing(monkeypatch):
    from ingestion.lexical.bm25_index import BM25Index

    import services.search_service.autocomplete as ac
    monkeypatch.setattr(ac, "get_bm25_index", lambda: BM25Index())

    suggestions = ac.build_autocomplete("loan", "en", limit=5, catalog_only=True)
    assert all(s.reason != "bm25_title_match" for s in suggestions)


def _prefix_index():
    """Corpus mirroring the real NBE titles used by these regressions."""
    from ingestion.lexical.bm25_index import BM25Index
    from shared.schemas import ChunkRecord

    index = BM25Index()
    index.build([
        ChunkRecord(
            chunk_id="c1", document_id="d1", chunk_index=0, content_hash="h1",
            title="National Bank of Egypt - Al Ahly Points", url="https://nbe.com.eg/points",
            language="en", text="Al Ahly points loyalty program details", doc_type="page",
            category="", is_stub=False, canonical_url_slug="",
        ),
        ChunkRecord(
            chunk_id="c2", document_id="d2", chunk_index=1, content_hash="h2",
            title="National Bank of Egypt - Al Ahly Business", url="https://nbe.com.eg/business",
            language="en", text="Al Ahly Business finance programs", doc_type="page",
            category="", is_stub=False, canonical_url_slug="",
        ),
        ChunkRecord(
            chunk_id="c3", document_id="d3", chunk_index=2, content_hash="h3",
            title="National Bank of Egypt - Debit Cards", url="https://nbe.com.eg/debit",
            language="en", text="Debit card fees and limits", doc_type="page",
            category="", is_stub=False, canonical_url_slug="",
        ),
    ])
    return index


def test_partial_word_prefix_matches_title(monkeypatch):
    """A half-typed word must already suggest the page title ("Al Ahly poi")."""
    import services.search_service.autocomplete as ac

    monkeypatch.setattr(ac, "get_bm25_index", _prefix_index)
    labels = [s.label for s in ac.build_autocomplete("al ahly poi", "en", limit=5, catalog_only=True)]
    assert "Al Ahly Points" in labels


def test_no_space_prefix_matches_title(monkeypatch):
    """Typing the brand without spaces or with mixed case must still match."""
    import services.search_service.autocomplete as ac

    monkeypatch.setattr(ac, "get_bm25_index", _prefix_index)
    for query in ("AlAhl", "alahl", "AL AHL", "alahlypoi"):
        labels = [s.label for s in ac.build_autocomplete(query, "en", limit=5, catalog_only=True)]
        assert "Al Ahly Points" in labels, query


def test_typo_in_query_suggests_correct_title(monkeypatch):
    """A forgotten letter ("ponts") must be corrected to the real page title."""
    import services.search_service.autocomplete as ac

    monkeypatch.setattr(ac, "get_bm25_index", _prefix_index)
    labels = [s.label for s in ac.build_autocomplete("al ahly ponts", "en", limit=5, catalog_only=True)]
    assert "Al Ahly Points" in labels
    single = [s.label for s in ac.build_autocomplete("debitt", "en", limit=5, catalog_only=True)]
    assert "Debit Cards" in single


def test_case_insensitive_title_match(monkeypatch):
    import services.search_service.autocomplete as ac

    monkeypatch.setattr(ac, "get_bm25_index", _prefix_index)
    labels = [s.label for s in ac.build_autocomplete("debit card", "en", limit=5, catalog_only=True)]
    assert "Debit Cards" in labels


def test_prefix_hits_rank_above_in_document_bm25_hits(monkeypatch):
    import services.search_service.autocomplete as ac

    monkeypatch.setattr(ac, "get_bm25_index", _prefix_index)
    suggestions = ac.build_autocomplete("al ahly poi", "en", limit=5, catalog_only=True)
    assert suggestions[0].label == "Al Ahly Points"


def test_typo_correction_does_not_match_short_noise(monkeypatch):
    """Short tokens must not fuzzy-match (2-3 letters would hit everything)."""
    import services.search_service.autocomplete as ac

    monkeypatch.setattr(ac, "get_bm25_index", _prefix_index)
    labels = [s.label for s in ac.build_autocomplete("xyz qq", "en", limit=5, catalog_only=True)]
    assert "Al Ahly Points" not in labels
    assert "Debit Cards" not in labels
