"""Autocomplete suggestions while the user types."""

from __future__ import annotations

import re
from dataclasses import dataclass

from ingestion.embedding.vector_store import RetrievedChunk, VectorStore
from ingestion.lexical.bm25_index import get_bm25_index, tokenize_text
from services.rag.language import detect_language, prepare_query
from services.search_service.keyword_rank import apply_spacing_aliases, extract_query_terms, keyword_overlap_score
from services.search_service.query_catalog import TOPIC_QUERIES_AR, TOPIC_QUERIES_EN, catalog_for_language
from services.search_service.query_expand import expand_query, expand_query_intent
from shared.arabic_normalize import normalize_arabic
from shared.schemas import SearchSuggestion

MIN_QUERY_LENGTH = 2

# Score for a title that starts with what the user typed (or a typo-corrected
# variant of it), plus a small penalty for matches deeper in the title.
# Sits above BM25 in-document hits so half-typed words lead the dropdown.
_TITLE_PREFIX_SCORE = 0.94

# Corporate prefix the scraper prepends to most page titles ("National Bank
# of Egypt - Al Ahly points"). Suggestions feed the search box, where the
# prefix is dead weight that dilutes BM25 — keep only the meaningful part.
_TITLE_PREFIXES = (
    "National Bank of Egypt - ",
    "البنك الأهلى المصرى - ",
    "البنك الأهلي المصرى - ",
)


def _clean_title(title: str) -> str:
    for prefix in _TITLE_PREFIXES:
        if title.startswith(prefix):
            cleaned = title[len(prefix) :].strip()
            # Keep the full title when the rest is generic or too short
            # ("Home", "FAQs", "ارشادات") so the suggestion still identifies
            # the page; multi-word remainders are always specific enough.
            is_specific = len(cleaned) >= 4 and (" " in cleaned or "\u0600" <= cleaned[0] <= "\u06FF")
            return cleaned if is_specific else title
    return title


def _normalize_for_match(text: str, language: str) -> str:
    lowered = text.lower().strip()
    if language == "ar":
        return normalize_arabic(lowered)
    return lowered


def _catalog_score(query_norm: str, entry_query: str, entry_keywords: tuple[str, ...], language: str) -> float:
    entry_norm = _normalize_for_match(entry_query, language)
    if not query_norm:
        return 0.0
    if entry_norm.startswith(query_norm):
        return 1.0
    if query_norm in entry_norm:
        return 0.82
    for keyword in entry_keywords:
        keyword_norm = _normalize_for_match(keyword, language)
        if keyword_norm.startswith(query_norm) or query_norm in keyword_norm:
            return 0.72
    terms = extract_query_terms(query_norm, language)
    if terms:
        overlap = keyword_overlap_score(entry_norm, terms, language)
        if overlap >= 0.34:
            return 0.55 + overlap * 0.3
    return 0.0


_PUNCT_RE = re.compile(r"[^0-9a-z\u0600-\u06FF]+")
_AR_ARTICLE = "ال"


@dataclass(frozen=True)
class _TitleEntry:
    """A page title prepared for prefix / typo matching."""

    label: str
    language: str
    url: str | None
    tokens: tuple[str, ...]
    compact: str
    word_starts: tuple[int, ...]


# Titles are re-scanned on every keystroke, so the normalized form is built
# once per index (keyed by identity + size to survive rebuilds).
_TITLE_ENTRY_CACHE: dict[tuple[int, int], list[_TitleEntry]] = {}


def _title_key(text: str, language: str) -> str:
    """Lowercased, alias-respaced, punctuation-free title text."""
    lowered = apply_spacing_aliases(_clean_title(text).lower())
    if language == "ar":
        lowered = normalize_arabic(lowered)
    return _PUNCT_RE.sub(" ", lowered).strip()


def _build_title_entries(index: object) -> list[_TitleEntry]:
    key = (id(index), index.size)  # type: ignore[attr-defined]
    cached = _TITLE_ENTRY_CACHE.get(key)
    if cached is not None:
        return cached

    entries: list[_TitleEntry] = []
    seen: set[str] = set()
    for chunk in index.chunks():  # type: ignore[attr-defined]
        label = _clean_title(chunk.title.strip())
        if not label:
            continue
        dedupe_key = label.lower()
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)
        entry_language = chunk.language if chunk.language in {"ar", "en"} else "en"
        tokens = tuple(_title_key(label, entry_language).split())
        if not tokens:
            continue
        compact_parts: list[str] = []
        word_starts: list[int] = []
        cursor = 0
        for token in tokens:
            word_starts.append(cursor)
            compact_parts.append(token)
            cursor += len(token)
        entries.append(
            _TitleEntry(
                label=label,
                language=entry_language,
                url=chunk.url or None,
                tokens=tokens,
                compact="".join(compact_parts),
                word_starts=tuple(word_starts),
            )
        )

    # Bound the cache so long-lived processes cannot accumulate stale indexes.
    if len(_TITLE_ENTRY_CACHE) > 8:
        _TITLE_ENTRY_CACHE.clear()
    _TITLE_ENTRY_CACHE[key] = entries
    return entries


def _edit_distance_within(left: str, right: str, limit: int) -> bool:
    """Bounded Levenshtein check — cheap enough for per-keystroke matching."""
    if left == right:
        return True
    if abs(len(left) - len(right)) > limit:
        return False
    previous = list(range(len(right) + 1))
    for i, left_char in enumerate(left, 1):
        current = [i] + [0] * len(right)
        row_best = current[0]
        for j, right_char in enumerate(right, 1):
            current[j] = min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + (left_char != right_char),
            )
            row_best = min(row_best, current[j])
        # Row minima never decrease, so a whole row above the budget means
        # the final distance cannot come back under the limit.
        if row_best > limit:
            return False
        previous = current
    return previous[-1] <= limit


def _typo_budget(token: str) -> int:
    """Edit distance allowed for a query token: 0 / 1 / 2 by length."""
    if len(token) >= 8:
        return 2
    if len(token) >= 4:
        return 1
    return 0


def _strip_arabic_article(token: str) -> str:
    if token.startswith(_AR_ARTICLE) and len(token) - len(_AR_ARTICLE) >= 2:
        return token[len(_AR_ARTICLE) :]
    return token


def _token_kind(query_token: str, title_token: str, *, allow_typo: bool) -> str | None:
    """How a title token matches a query token: "prefix", "typo" or None."""
    query_stripped = _strip_arabic_article(query_token)
    title_stripped = _strip_arabic_article(title_token)
    if title_stripped.startswith(query_stripped) or title_token.startswith(query_token):
        return "prefix"
    if allow_typo:
        budget = _typo_budget(query_stripped)
        if budget and _edit_distance_within(query_stripped, title_stripped, budget):
            return "typo"
    return None


def _sequence_score(query_tokens: list[str], entry: _TitleEntry) -> float:
    """Score the query as consecutive prefixes of the title's words.

    Only one token may be corrected for typos per query so a sloppy first
    token cannot turn the whole dropdown into unrelated titles.
    """
    if not query_tokens:
        return 0.0
    for start in range(len(entry.tokens)):
        typo_left = 1
        matched = True
        used_typo = False
        for offset, query_token in enumerate(query_tokens):
            position = start + offset
            if position >= len(entry.tokens):
                matched = False
                break
            kind = _token_kind(query_token, entry.tokens[position], allow_typo=typo_left > 0)
            if kind is None:
                matched = False
                break
            if kind == "typo":
                typo_left -= 1
                used_typo = True
        if matched:
            score = _TITLE_PREFIX_SCORE if start == 0 else _TITLE_PREFIX_SCORE - 0.07
            if used_typo:
                score -= 0.05
            return score
    return 0.0


def _compact_score(query: str, entry: _TitleEntry) -> float:
    """Match titles typed without spaces ("alahl" → "Al Ahly points").

    Word-boundary anchored so "lahly" does not match mid-word, and the
    compact form is only used for 3+ characters to avoid flooding the
    dropdown with every title sharing a short fragment.
    """
    compact = "".join(query.split())
    if len(compact) < 3:
        return 0.0
    for index, start in enumerate(entry.word_starts):
        if entry.compact.startswith(compact, start):
            return _TITLE_PREFIX_SCORE if index == 0 else _TITLE_PREFIX_SCORE - 0.07
    return 0.0


def _title_prefix_matches(query: str, language: str, limit: int) -> list[SearchSuggestion]:
    """As-you-type title prefix and typo matches from the indexed corpus.

    BM25 only matches whole tokens, so a half-typed word ("Al Ahly poi") or
    a dropped letter ("ponts") never surfaced the intended page. This pass
    compares the query against page titles directly: every typed word must
    be a prefix of the matching title word, or within a small edit distance
    of it, and typing without spaces is supported.
    """
    index = get_bm25_index()
    if index.size == 0:
        return []

    entries = _build_title_entries(index)
    if not entries:
        return []

    if language == "ar":
        query_key = normalize_arabic(apply_spacing_aliases(query.strip().lower()))
    else:
        query_key = apply_spacing_aliases(query.strip().lower())
    query_key = _PUNCT_RE.sub(" ", query_key).strip()
    query_tokens = query_key.split()
    if not query_tokens:
        return []

    scored: list[tuple[float, _TitleEntry]] = []
    for entry in entries:
        # Same-language titles only: the dropdown is shown per language mode
        # and a cross-language hit is never what the typist is reaching for.
        if language in {"ar", "en"} and entry.language != language:
            continue
        score = max(_sequence_score(query_tokens, entry), _compact_score(query_key, entry))
        if score > 0:
            scored.append((score, entry))

    scored.sort(key=lambda item: (-item[0], len(item[1].label), item[1].label.lower()))
    return [
        SearchSuggestion(
            query=entry.label,
            label=entry.label,
            url=entry.url,
            reason="bm25_title_match",
            score=round(score, 3),
        )
        for score, entry in scored[:limit]
    ]


def _bm25_title_matches(query: str, language: str, limit: int) -> list[SearchSuggestion]:
    # "alahly points" must match pages titled "Al Ahly Points": re-space
    # before BM25 so compound brand words tokenize like the corpus does.
    """Suggest real page titles from the standalone BM25 index (no embedder).

    Traditional mode fetches autocomplete on every keystroke (catalog_only=True)
    so it must never touch the vector store; this source keeps suggestions
    grounded in the actual indexed corpus instead of only the small static
    query catalog. Prefix/typo title hits come first so a partially typed
    word ("Al Ahly poi") or a missed letter ("ponts") still finds the page.
    """
    index = get_bm25_index()
    if index.size == 0:
        return []

    query_tokens = tokenize_text(query, language)
    if not query_tokens:
        return []

    # Exact BM25 ranking, then fall back to normalized-substring title match
    # for partial/inflected prefixes that tokenize differently.
    scored: list[tuple[str, str, str | None, float]] = []
    for chunk, bm25_score in index.query(apply_spacing_aliases(query), language, top_k=limit * 4):
        title = _clean_title(chunk.title.strip())
        if title:
            # Normalize raw BM25 doc scores into a stable 0..1 band below the
            # static-catalog scores (catalog stays authoritative up top).
            scored.append((title, chunk.language, chunk.url, min(bm25_score, 12.0) / 12.0 * 0.85))

    if not scored:
        query_norm = _normalize_for_match(query, language)
        spacing_norm = _normalize_for_match(apply_spacing_aliases(query), language)
        seen_substring: set[str] = set()
        for chunk in index._chunks:
            title_norm = _normalize_for_match(chunk.title, chunk.language or language)
            matched = (
                (query_norm and query_norm in title_norm)
                or (spacing_norm != query_norm and spacing_norm in title_norm)
            )
            if matched:
                title = _clean_title(chunk.title.strip())
                if title and title not in seen_substring:
                    seen_substring.add(title)
                    # Prefix hits rank above mid-title hits; other-language
                    # titles rank below same-language ones so the dropdown
                    # stays clean unless the corpus is nearly empty.
                    same_language = language == "auto" or chunk.language == language
                    starts = title_norm.startswith(spacing_norm or query_norm)
                    base = 0.35 if starts else 0.25
                    scored.append((title, chunk.language, chunk.url, base if same_language else base - 0.2))

    suggestions = _title_prefix_matches(query, language, limit)
    seen: set[str] = set(suggestion.label.lower() for suggestion in suggestions)
    scored.sort(key=lambda item: item[3], reverse=True)
    for title, title_language, url, score in scored:
        if title.lower() in seen:
            continue
        seen.add(title.lower())
        suggestions.append(
            SearchSuggestion(
                query=_query_from_title(title, title_language or language),
                label=title,
                url=url or None,
                reason="bm25_title_match",
                score=round(score, 3),
            )
        )
        if len(suggestions) >= limit:
            break
    return suggestions


def _query_from_title(title: str, language: str) -> str:
    # Suggestion chips feed back into the search box; keep them as raw terms
    # (no "What is ...?" wrapper) so the keyword engine ranks BM25 tokens.
    return title


def _topic_matches(query: str, language: str) -> list[SearchSuggestion]:
    catalog = TOPIC_QUERIES_AR if language == "ar" else TOPIC_QUERIES_EN
    query_norm = _normalize_for_match(query, language)
    suggestions: list[SearchSuggestion] = []
    for key, suggested_query in catalog.items():
        key_norm = _normalize_for_match(key, language)
        if key_norm in query_norm or query_norm in key_norm:
            suggestions.append(
                SearchSuggestion(
                    query=suggested_query,
                    label=suggested_query,
                    reason="topic_match",
                    score=0.9,
                )
            )
    return suggestions


def _catalog_matches(query: str, language: str, limit: int) -> list[SearchSuggestion]:
    query_norm = _normalize_for_match(query, language)
    scored: list[SearchSuggestion] = []
    for entry in catalog_for_language(language):
        score = _catalog_score(query_norm, entry.query, entry.keywords, language)
        if score <= 0:
            continue
        scored.append(
            SearchSuggestion(
                query=entry.query,
                label=entry.label,
                reason="catalog_match",
                score=round(score, 3),
            )
        )
    scored.sort(key=lambda item: item.score or 0.0, reverse=True)
    return scored[:limit]


def _semantic_matches(
    query: str,
    language: str,
    vector_store: VectorStore,
    limit: int,
) -> list[SearchSuggestion]:
    expanded = expand_query(query, language)
    embed_query = prepare_query(expanded, language)
    chunks = vector_store.query(embed_query, max(limit * 2, 6))
    suggestions: list[SearchSuggestion] = []
    seen_titles: set[str] = set()

    for chunk in chunks:
        title = chunk.title.strip()
        if not title or len(title) < 3:
            continue
        title_key = title.lower()
        if title_key in seen_titles:
            continue

        terms = extract_query_terms(query, language)
        overlap = keyword_overlap_score(f"{title} {chunk.text[:240]}", terms, language) if terms else 0.0
        if overlap < 0.18:
            continue

        seen_titles.add(title_key)

        suggested_query = _query_from_chunk(chunk, language)
        suggestions.append(
            SearchSuggestion(
                query=suggested_query,
                label=title,
                url=chunk.url,
                reason="semantic_match",
                score=round(chunk.score, 3),
            )
        )
    return suggestions[:limit]


def _query_from_chunk(chunk: RetrievedChunk, language: str) -> str:
    title = chunk.title.strip()
    if language == "ar":
        if len(title) >= 4 and re.search(r"[\u0600-\u06FF]", title):
            return f"ما هي {title}؟"
        return "شهادات الادخار في البنك الأهلي"
    if title:
        return f"What is {title}?"
    return "NBE certificates and services"


def build_autocomplete(
    query: str,
    language: str = "auto",
    limit: int = 8,
    vector_store: VectorStore | None = None,
    *,
    catalog_only: bool = False,
) -> list[SearchSuggestion]:
    """Suggest queries while typing.

    catalog_only=True skips the vector-store semantic pass — used by the
    traditional-search UX to keep keystroke latency low. The store must be
    created lazily: VectorStore() eagerly builds a Chroma client and loads
    the BGE-M3 embedder, which catalog-only keystrokes must never pay for.
    """
    store = None if catalog_only else (vector_store or VectorStore())
    resolved_language = detect_language(query, language)
    trimmed = query.strip()

    if not trimmed:
        popular = catalog_for_language(resolved_language)[:limit]
        return [
            SearchSuggestion(query=item.query, label=item.label, reason="popular", score=1.0)
            for item in popular
        ]

    if len(trimmed) < MIN_QUERY_LENGTH:
        return []

    merged: list[SearchSuggestion] = []
    seen: set[str] = set()

    expanded = expand_query_intent(trimmed, resolved_language)
    if expanded and expanded.strip() != trimmed:
        merged.append(
            SearchSuggestion(
                query=expanded,
                label=expanded,
                reason="expanded_query",
                score=0.95,
            )
        )
        seen.add(expanded.lower())

    semantic_items = (
        []
        if catalog_only
        else _semantic_matches(trimmed, resolved_language, store, limit)  # type: ignore[arg-type]
    )
    for item in (
        _topic_matches(trimmed, resolved_language)
        + _catalog_matches(trimmed, resolved_language, limit)
        + _bm25_title_matches(trimmed, resolved_language, limit)
        + semantic_items
    ):
        key = item.query.lower().strip()
        if not key or key in seen:
            continue
        seen.add(key)
        merged.append(item)

    # The same title can arrive from both the BM25 and the prefix/typo pass;
    # keep the highest-scoring copy instead of the first one seen.
    best_by_key: dict[str, SearchSuggestion] = {}
    for item in merged:
        key = item.query.lower().strip()
        current = best_by_key.get(key)
        if current is None or (item.score or 0.0) > (current.score or 0.0):
            best_by_key[key] = item
    merged = list(best_by_key.values())

    merged.sort(key=lambda item: item.score or 0.0, reverse=True)
    return merged[:limit]
