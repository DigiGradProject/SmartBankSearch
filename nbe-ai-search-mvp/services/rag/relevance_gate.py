"""Answer relevance gate — abstain instead of answering from unrelated pages.

Dense retrieval always returns its nearest vectors and BM25 returns any page
that shares one word with the query, so retrieval alone never says "this query
is not about anything we indexed". Two live failure classes came from that:

  * A query naming ANOTHER bank ("Banque Misr", "CIB") retrieved NBE pages and
    the LLM then answered from them — the index is NBE-only, so nothing about
    other banks can be answered from it.
  * A query with a nonsense entity ("hamada cash") matched the single word
    "cash" and was answered from unrelated banking pages.

The gate asks the one question generation cannot answer for itself: do the
retrieved pages actually contain the words that make the query about a topic?
Query content terms (request filler, action verbs and NBE's own names
excluded) must be supported together by a retrieved page. Arabic inflection
and English plurals are tolerated; typo matching uses page titles rather than
arbitrary words in large bodies. If fewer than
`answer_min_term_coverage` of the terms are present, the caller abstains with
"no answer found" instead of generating from unrelated evidence.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from typing import Protocol, Sequence, TypeVar

from services.search_service.keyword_rank import (
    REQUEST_FILLER_TERMS,
    apply_spacing_aliases,
)
from shared.arabic_normalize import normalize_arabic
from shared.config import settings

_AR_TERM = re.compile(r"[\u0600-\u06FF]{3,}")
_EN_TERM = re.compile(r"[a-z]{3,}")

# The corpus is the NBE site: these words name the bank, not a topic, and they
# appear on nearly every page. Counting them as evidence would let any query
# look "supported" by the site template.
_SITE_TERMS = frozenset(
    {
        "national", "bank", "banks", "banking", "egypt", "nbe", "site", "website",
        "بنك", "البنك", "بنوك", "البنوك", "اهلي", "الاهلي", "مصري", "المصري",
        "بنكي", "بنكيه", "البنكي", "مصرفي", "مصرفيه", "موقع", "الموقع",
    }
)

# Action/request verbs name what the user wants to DO, not what the page is
# about: a live query "ازاي اعمل بظاقه بنكية" (how do I make a bank card) was
# rejected because "اعمل" could never appear in the evidence. Arabic entries
# are normalized (أ/إ→ا, ة→ه, ى→ي).
_ACTION_TERMS = frozenset(
    {
        "make", "open", "apply", "submit", "get", "find", "check", "use",
        "know", "learn", "see", "look", "ask", "help", "available",
        "اعمل", "افتح", "احصل", "اطلع", "اقدر", "اقدم", "ابدا", "ابغى",
        "محتاج", "عندي", "اشتري", "استخدم", "ابحث", "احول", "اسال",
        "طريقه", "خطوات",
    }
)

_AR_WORD = re.compile(r"[\u0600-\u06FF]+")
_EN_WORD = re.compile(r"[a-z]{3,}")
# Typo tolerance: users mistype product words often ("بظاقه" for "بطاقة"),
# and a typo must not look like an unsupported topic.
_FUZZY_CUTOFF = 0.8
_FUZZY_MIN_LEN = 4

# Standard currency names/codes are equivalent topic terms, not typos.
_CURRENCY_NAMES = {
    'usd': r'\b(?:usd|us dollars?|u\.s\. dollars?|american dollars?)\b',
    'eur': r'\b(?:eur|euros?)\b',
    'gbp': r'\b(?:gbp|pounds? sterling|british pounds?)\b',
    'egp': r'\b(?:egp|egyptian pounds?)\b',
    'jpy': r'\b(?:jpy|japanese yen|yens?)\b',
}


def _english_topics(text: str) -> str:
    text = apply_spacing_aliases(text).lower()
    for code, pattern in _CURRENCY_NAMES.items():
        text = re.sub(pattern, code, text)
    return text

# Banks other than NBE. The index holds NBE pages only, so a query about one of
# these can never be answered from it — matching a shared word ("bank", "rate")
# is exactly the failure this list prevents. Latin markers are matched as whole
# words; Arabic markers are compared on normalized text (أ/إ→ا, ة→ه, ى→ي).
_OTHER_BANK_MARKERS = (
    "banque misr",
    "bank misr",
    "misr bank",
    "cib",
    "commercial international bank",
    "qnb",
    "qatar national bank",
    "alexbank",
    "banque du caire",
    "hsbc",
    "credit agricole",
    "saib",
    "faisal bank",
    "al baraka",
    "eg bank",
    "egyptian gulf bank",
    "attijariwafa",
    "بنك مصر",
    "بنك القاهره",
    "البنك التجاري الدولي",
    "سي اي بي",
    "بنك قطر الوطني",
    "بنك الاسكندريه",
    "كريدي اجريكول",
    "بنك فيصل",
    "البركه",
    "بنك الاستثمار العربي",
)


class EvidenceChunk(Protocol):
    """Anything page-shaped enough to judge: hybrid/traditional chunks both fit."""

    title: str
    text: str


@dataclass(frozen=True)
class RelevanceVerdict:
    """Outcome of the gate for one query + one retrieved evidence set."""

    relevant: bool
    coverage: float = 1.0
    missing: tuple[str, ...] = ()
    reason: str = ""
    other_bank: str | None = None

    @property
    def abstention_reason(self) -> str:
        if self.reason == "out_of_scope_bank":
            return "out_of_scope_bank"
        if self.reason == "ambiguous_query":
            return "ambiguous_query"
        return "off_topic_query"


def mentioned_other_bank(query: str) -> str | None:
    """Name of a non-NBE bank the query asks about, if any."""
    normalized = normalize_arabic(query.lower())
    for marker in _OTHER_BANK_MARKERS:
        if marker.isascii():
            if re.search(rf"(?<![a-z]){re.escape(marker)}(?![a-z])", normalized):
                return marker
        elif marker in normalized:
            return marker
    return None


def _traditional_stopwords() -> tuple[frozenset[str], frozenset[str]]:
    """Gated query prep's stopwords, imported lazily (avoids an import cycle:
    traditional.py imports this module for the gate)."""
    from services.search_service.traditional import STOPWORDS_AR, STOPWORDS_EN

    return STOPWORDS_AR, STOPWORDS_EN


def _light_stem_ar(token: str) -> str:
    from services.search_service.traditional import light_stem_ar

    return light_stem_ar(token)


def _content_terms(query: str) -> list[tuple[str, str]]:
    """Topic-bearing query words, one set per script, in query order."""
    stopwords_ar, stopwords_en = _traditional_stopwords()
    terms: list[tuple[str, str]] = []
    seen: set[str] = set()
    for language, text in (
        ("ar", normalize_arabic(query)),
        ("en", _english_topics(query)),
    ):
        pattern = _AR_TERM if language == "ar" else _EN_TERM
        stopwords = stopwords_ar if language == "ar" else stopwords_en
        for token in pattern.findall(text):
            if (
                token in seen
                or token in _SITE_TERMS
                or token in _ACTION_TERMS
                or token in REQUEST_FILLER_TERMS
                or token in stopwords
            ):
                continue
            seen.add(token)
            terms.append((language, token))
    return terms


def _haystacks(chunks: Sequence[EvidenceChunk]) -> tuple[str, str]:
    raw = "\n".join(
        f"{getattr(chunk, 'title', '') or ''}\n{getattr(chunk, 'text', '') or ''}"
        for chunk in chunks
    )
    return normalize_arabic(raw), _english_topics(raw)


def _fuzzy_present(term: str, tokens: set[str]) -> bool:
    if len(term) < _FUZZY_MIN_LEN or not tokens:
        return False
    return bool(difflib.get_close_matches(term, tokens, n=1, cutoff=_FUZZY_CUTOFF))


def _term_present(
    language: str,
    term: str,
    arabic: str,
    english: str,
    arabic_tokens: set[str],
    english_tokens: set[str],
    *,
    allow_fuzzy: bool = True,
) -> bool:
    if language == "ar":
        if term in arabic_tokens:
            return True
        stem = _light_stem_ar(term)
        if len(stem) >= 3 and any(
            _light_stem_ar(token) == stem or _light_stem_ar(token) == stem + "ا"
            for token in arabic_tokens
        ):
            return True
        return allow_fuzzy and _fuzzy_present(term, arabic_tokens)

    variants = {term}
    if term.endswith("s") and len(term) >= 5:
        variants.add(term[:-1])
    elif term.endswith("y") and len(term) >= 5:
        variants.add(term[:-1] + "ies")
    else:
        variants.update((term + "s", term + "es"))
    if any(re.search(rf"\b{re.escape(v)}\b", english) for v in variants):
        return True
    return allow_fuzzy and _fuzzy_present(term, english_tokens)


def _page_evidence(chunks: Sequence[EvidenceChunk]) -> list[list[EvidenceChunk]]:
    """Keep chunks of one page together without borrowing another page's topic."""
    pages: dict[str, list[EvidenceChunk]] = {}
    for index, chunk in enumerate(chunks):
        # Arabic and English variants of the same product are one evidence
        # page for code-switched queries, not unrelated topics.
        url = getattr(chunk, "url", None)
        key = (re.sub(r"/(?:ar|en)/", "/", url, flags=re.I) if url else None)
        key = (key or getattr(chunk, "document_id", None)
               or getattr(chunk, "title", None) or str(index))
        pages.setdefault(key, []).append(chunk)
    return list(pages.values())


def _page_matches(
    terms: list[tuple[str, str]], chunks: Sequence[EvidenceChunk], *, titles_only: bool = False
) -> list[str]:
    arabic, english = _haystacks(chunks)
    arabic_tokens = set(_AR_WORD.findall(arabic))
    english_tokens = set(_EN_WORD.findall(english))
    titles = "\n".join(chunk.title or "" for chunk in chunks)
    title_ar = normalize_arabic(titles)
    title_en = _english_topics(titles)
    title_ar_tokens = set(_AR_WORD.findall(title_ar))
    title_en_tokens = set(_EN_WORD.findall(title_en))
    if titles_only:
        arabic, english = title_ar, title_en
        arabic_tokens, english_tokens = title_ar_tokens, title_en_tokens
    return [term for language, term in terms if (
        _term_present(language, term, arabic, english, arabic_tokens, english_tokens,
                      allow_fuzzy=False)
        or _term_present(language, term, title_ar, title_en, title_ar_tokens, title_en_tokens)
    )]


def assess_evidence(
    query: str,
    chunks: Sequence[EvidenceChunk],
    *,
    require_topic_anchor: bool = True,
) -> RelevanceVerdict:
    """Judge whether `chunks` can support an answer to `query`.

    Fails open (relevant) when the gate is disabled, when there is no evidence
    to judge (callers already abstain on empty retrieval), or when the query has
    no topic words (pure request filler — handled by the retrieval layers).
    """
    if not settings.answer_relevance_gate_enabled:
        return RelevanceVerdict(relevant=True)

    other_bank = mentioned_other_bank(query)
    if other_bank:
        return RelevanceVerdict(
            relevant=False,
            coverage=0.0,
            reason="out_of_scope_bank",
            other_bank=other_bank,
        )

    if not chunks:
        return RelevanceVerdict(relevant=True)

    terms = _content_terms(query)
    if not terms:
        return RelevanceVerdict(relevant=True)

    # A lone incidental body word does not identify the requested bank topic.
    # Recognized currency codes are a deliberate exception: exchange-rate
    # pages normally name the currency in a table rather than in the title.
    if require_topic_anchor and len(terms) == 1 and terms[0][1] not in _CURRENCY_NAMES:
        if not any(_page_matches(terms, page, titles_only=True) for page in _page_evidence(chunks)):
            return RelevanceVerdict(relevant=False, coverage=0.0, reason="ambiguous_query")

    # Any ranked page can establish support, but separate unrelated pages
    # cannot collectively manufacture it. Fuzzy body matches are especially
    # unsafe: every long page contains incidental near-neighbours.
    matched = max((_page_matches(terms, page) for page in _page_evidence(chunks)), key=len)
    missing = [term for _, term in terms if term not in matched]
    coverage = len(matched) / len(terms)
    if not missing:
        return RelevanceVerdict(relevant=True, coverage=1.0)

    # In a short topic phrase every word distinguishes the requested product
    # or feature. Accepting two of three would authorize an unknown product
    # merely because it also contains generic words such as "cash account".
    required_coverage = 1.0 if len(terms) <= 3 else settings.answer_min_term_coverage
    if coverage < required_coverage:
        return RelevanceVerdict(
            relevant=False,
            coverage=coverage,
            missing=tuple(missing),
            reason="low_term_coverage",
        )
    return RelevanceVerdict(
        relevant=True,
        coverage=coverage,
        missing=tuple(missing),
    )


_Evidence = TypeVar('_Evidence', bound=EvidenceChunk)


def supported_evidence(query: str, chunks: Sequence[_Evidence]) -> list[_Evidence]:
    """Preserve rank order while excluding pages that cannot support the query."""
    if not assess_evidence(query, chunks).relevant:
        return []
    supported_ids = {
        id(chunk)
        for page in _page_evidence(chunks)
        if assess_evidence(query, page, require_topic_anchor=False).relevant
        for chunk in page
    }
    return [chunk for chunk in chunks if id(chunk) in supported_ids]
