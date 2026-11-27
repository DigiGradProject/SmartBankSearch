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
excluded) are matched against the retrieved titles/bodies, tolerating Arabic
inflection (light stem), English plurals and typos. If fewer than
`answer_min_term_coverage` of the terms are present, the caller abstains with
"no answer found" instead of generating from unrelated evidence.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass
from typing import Protocol, Sequence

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
        ("en", apply_spacing_aliases(query).lower()),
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
    return normalize_arabic(raw), apply_spacing_aliases(raw).lower()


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
) -> bool:
    if language == "ar":
        if term in arabic:
            return True
        stem = _light_stem_ar(term)
        if len(stem) >= 3 and stem != term and stem in arabic:
            return True
        return _fuzzy_present(term, arabic_tokens)

    variants = {term}
    if term.endswith("s") and len(term) >= 5:
        variants.add(term[:-1])
    elif term.endswith("y") and len(term) >= 5:
        variants.add(term[:-1] + "ies")
    else:
        variants.update((term + "s", term + "es"))
    if any(re.search(rf"\b{re.escape(v)}\b", english) for v in variants):
        return True
    return _fuzzy_present(term, english_tokens)


def assess_evidence(
    query: str,
    chunks: Sequence[EvidenceChunk],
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

    arabic, english = _haystacks(chunks)
    arabic_tokens = set(_AR_WORD.findall(arabic))
    english_tokens = set(_EN_WORD.findall(english))
    matched: list[str] = []
    missing: list[str] = []
    for language, term in terms:
        if _term_present(language, term, arabic, english, arabic_tokens, english_tokens):
            matched.append(term)
        else:
            missing.append(term)

    coverage = len(matched) / len(terms)

    # No per-rank rule on purpose: titles are short and BM25 rank is noisy
    # (a typo query ranked an unrelated page first), while the terms found
    # anywhere in the retrieved evidence still name the topic that citations
    # will select. Coverage alone decides.
    if not missing:
        return RelevanceVerdict(relevant=True, coverage=1.0)

    if coverage < settings.answer_min_term_coverage:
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
