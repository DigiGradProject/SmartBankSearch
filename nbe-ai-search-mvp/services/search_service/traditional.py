"""Traditional (keyword) search — BM25-only, no LLM, no reranker, no business rules.

Design (docs/plan-traditional-search.md, Decisions #1–#3):
  * Query prep strips stopwords, expands banking synonyms, and adds light
    stem variants (Arabic prefix/suffix, English plural) so inflected queries
    match un-inflected documents (dual-token: raw OR stemmed).
  * Results are grouped per page (canonical URL) — 809 chunks must never leak
    into the UI as duplicates of the same page.
  * BM25 raw scores are min-max normalized per language block for display.
  * Same-language results rank first; when fewer than
    `keyword_fill_min_results` pages are found, the other language fills the
    remaining slots (per-result language tag drives RTL/LTR rendering).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ingestion.lexical.bm25_index import BM25Index, IndexedChunk, get_bm25_index, tokenize_text
from services.rag.language import detect_language
from services.rag.relevance_gate import assess_evidence, supported_evidence
from services.search_service.keyword_rank import (
    EN_SPACING_ALIASES,
    apply_spacing_aliases,
    extract_query_terms,
    has_topic_token,
    split_mixed_query,
)
from services.search_service.synonyms import expand_with_synonyms
from shared.arabic_normalize import normalize_arabic
from shared.config import settings
from shared.logging import get_logger
from shared.schemas import TraditionalResult
from shared.url_canonical import canonical_url_key

logger = get_logger(__name__)

WHITESPACE = re.compile(r"\s+")

# Function words only — content words must never land here.
STOPWORDS_AR = frozenset(
    {
        "من", "في", "علي", "عن", "الي", "ما", "ماذا", "هو", "هي", "هما",
        "كيف", "هل", "او", "و", "ثم", "هذا", "هذه", "ذلك", "تلك", "الذي",
        "التي", "الذين", "اي", "ايه", "عند", "مع", "بعد", "قبل", "بين",
        "كل", "بعض", "لا", "لم", "لن", "ان", "انه", "انها", "كان", "كانت",
        "ليس", "هناك", "لو", "مين", "فين", "امتي", "ازاي", "ليه", "حد",
    }
)
STOPWORDS_EN = frozenset(
    {
        "the", "and", "for", "are", "was", "were", "been", "does", "did",
        "how", "what", "when", "where", "which", "who", "whom", "why",
        "can", "could", "should", "would", "will", "shall", "may", "might",
        "must", "you", "your", "she", "its", "they", "them", "their",
        "this", "that", "these", "those", "with", "about", "from",
        "please", "tell", "show", "give", "get", "want", "need", "like",
        "his", "her", "him", "our", "not", "but", "any", "all",
        "to", "of", "in", "on", "at", "by", "is", "it", "as", "be",
        "or", "an", "do", "we", "into",
        # Filler superlatives common in navigation queries; their high IDF
        # otherwise dominates BM25 ("Where is the *nearest* branch?").
        "nearest", "closest", "nearby",
    }
)
STOPWORDS = {"ar": STOPWORDS_AR, "en": STOPWORDS_EN}

# One prefix + one suffix max, applied after normalize_arabic (ة→ه, ى→ي).
_AR_PREFIXES = ("وبال", "فبال", "وال", "بال", "كال", "فال", "لل", "ال")
_AR_SUFFIXES = ("اتها", "اتهم", "اتكم", "اتنا", "اتك", "ها", "هم", "هما", "كم", "كن", "نا", "ات", "ين", "ون", "ه")
_MIN_STEM_LEN = 3

# Arabic infix plurals (و inserted inside the root) that suffix stripping
# cannot recover: query قرض must also match documents saying قروض.
_AR_INFIX_PLURALS = {
    "قرض": "قروض",
    "بنك": "بنوك",
    "فرع": "فروع",
    "كتاب": "كتب",
    "مبلغ": "مبالغ",
    "قسم": "اقسام",
}

_TITLE_BOOST_WEIGHT = 0.15
# Title similarity is the DOMINANT signal: a page whose title contains the
# query's identifying tokens must beat a body-heavy page that merely mentions
# them more often (BM25 is frequency-driven; titles are not). A perfect
# title match multiplies the raw BM25 score by (1 + _TITLE_SIMILARITY_WEIGHT).
_TITLE_SIMILARITY_WEIGHT = 4.0
_TITLE_PHRASE_BONUS = 0.60
_BODY_PHRASE_BONUS = 0.25
# The score assigned to pages matching the query's *exact title* verbatim
# (corporate prefix stripped, spacing variants included). Set far above any
# realistic BM25 score so the intended page tops the ranking unconditionally;
# ties are broken by descending BM25 score (relevance) within the tier.
_TITLE_MATCH_SCORE = 10000.0

# Corporate prefix the scraper prepends to page titles ("National Bank of
# Egypt - Platinum"). Tokens from this prefix name the company, not the page:
# they are excluded from title-similarity matching so that a query like
# "National Bank of Egypt - Platinum" is judged by "platinum" alone instead
# of being diluted to 1/4 coverage on every corporate page.
_TITLE_PREFIXES = (
    "National Bank of Egypt - ",
    "البنك الأهلى المصرى - ",
    "البنك الأهلي المصرى - ",
)
_CORPORATE_PREFIX_TOKENS: dict[str, frozenset[str]] = {
    "en": frozenset(
        token.lower()
        for prefix in _TITLE_PREFIXES
        for token in prefix.split()
        if token != "-"
    ),
    "ar": frozenset(
        normalize_arabic(token)
        for prefix in _TITLE_PREFIXES
        for token in prefix.split()
        if token != "-"
    ),
}


def _title_match_tokens(terms: list[str], language: str) -> list[str]:
    """Query tokens that identify the *page*, with corporate-prefix words out.

    Only filtered when the query also has identifying tokens left: a bare
    "national bank of egypt" query keeps its tokens and behaves normally.
    """
    prefix_tokens = _CORPORATE_PREFIX_TOKENS.get(language, frozenset())
    if not prefix_tokens:
        return list(terms)
    kept = [term for term in terms if term not in prefix_tokens]
    return kept if kept else list(terms)

_SNIPPET_TERM_WINDOW = 60

# Mixed-script queries search both language partitions; the block of the
# NON-dominant script is scaled down so the page list still leads with the
# language the query itself resolves to.
_MIXED_OTHER_SCRIPT_WEIGHT = 0.92


def light_stem_ar(token: str) -> str:
    """Arabic light stemmer — conservative, query-time only."""
    stemmed = token
    for prefix in _AR_PREFIXES:
        if stemmed.startswith(prefix) and len(stemmed) - len(prefix) >= _MIN_STEM_LEN:
            stemmed = stemmed[len(prefix):]
            break
    for suffix in _AR_SUFFIXES:
        if stemmed.endswith(suffix) and len(stemmed) - len(suffix) >= _MIN_STEM_LEN:
            stemmed = stemmed[: -len(suffix)]
            break
    return stemmed


def light_stem_en(token: str) -> str:
    """English plural stripper — conservative, query-time only.

    Requires ≥4 remaining characters so "rates" stays "rates" instead of
    degrading to "rat"; short words are left untouched.
    """
    if len(token) >= 7 and token.endswith("ies"):
        return token[:-3] + "y"
    # -es is only a plural marker after sibilants (classes→class, boxes→box);
    # otherwise certificates must keep its final e (strip plain -s).
    if len(token) >= 6 and token.endswith(("ses", "xes", "zes", "ches", "shes")):
        return token[:-2]
    if (
        len(token) >= 5
        and token.endswith("s")
        and not token.endswith(("ss", "us", "is"))
    ):
        return token[:-1]
    return token


def light_stem(token: str, language: str) -> str:
    return light_stem_ar(token) if language == "ar" else light_stem_en(token)


@dataclass(frozen=True)
class KeywordQuery:
    """Prepared keyword query: what BM25 sees vs what the UI highlights."""

    original_query: str
    language: str
    effective: bool
    bm25_query: str = ""
    terms_by_language: dict[str, list[str]] = field(default_factory=dict)
    phrases_by_language: dict[str, list[str]] = field(default_factory=dict)


def prepare_keyword_query(query: str, language: str = "auto") -> KeywordQuery:
    """Build the BM25 query text and per-language highlight terms."""
    resolved = detect_language(query.strip(), language if language in {"ar", "en"} else "auto")
    other = "en" if resolved == "ar" else "ar"

    def _terms_for(lang: str) -> list[str]:
        # Highlight terms only — function words must never be highlighted.
        terms = [t for t in extract_query_terms(query, lang) if t not in STOPWORDS[lang]]
        if lang == "ar":
            for term in list(terms):
                infix = _AR_INFIX_PLURALS.get(term)
                if infix and infix not in terms:
                    terms.append(infix)
        stems = [light_stem(term, lang) for term in terms]
        for stem in stems:
            if len(stem) >= _MIN_STEM_LEN and stem not in terms:
                terms.append(stem)
        return terms

    # Re-space compound brand words first ("alahly points" → "al ahly"): the
    # fixed index stores whole tokens, so BM25 can never match "alahly" to
    # the corpus's "Al Ahly" without this normalization.
    normalized_query = apply_spacing_aliases(query)
    tokens = tokenize_text(normalized_query, resolved)
    content = [token for token in tokens if token not in STOPWORDS[resolved]]
    content = content[: settings.keyword_max_query_tokens]

    terms_by_language = {resolved: _terms_for(resolved)}
    if not content:
        return KeywordQuery(
            original_query=query,
            language=resolved,
            effective=False,
            terms_by_language=terms_by_language,
        )

    cleaned = " ".join(content)
    expanded = expand_with_synonyms(cleaned, resolved)
    if resolved == "en":
        # Re-spaced form must reach BM25 verbatim: synonym expansion runs on
        # the raw words and can rejoin/re-shuffle them ("al ahly" → "alahly").
        expanded = apply_spacing_aliases(expanded)
        # Drop the original compound tokens ("alahly") that the re-spaced
        # query already covers, so BM25 doesn't weigh both variants.
        original_compounds = {
            token for token in cleaned.split() if token in EN_SPACING_ALIASES
        }
        if original_compounds:
            expanded = " ".join(
                token for token in expanded.split() if token not in original_compounds
            )

    extra_stems: list[str] = []
    for token in content:
        stem = light_stem(token, resolved)
        if stem != token and len(stem) >= _MIN_STEM_LEN and stem not in extra_stems:
            extra_stems.append(stem)
        # Mirror morphology: documents are often inflected while queries are
        # bare (AR: قرض vs القروض, سيارات vs سياره · EN: branch vs branches).
        # The fixed index stores whole tokens, so expand the query with the
        # inflected variants for BM25 OR matching.
        if resolved == "ar" and not token.startswith("ال"):
            variants = [f"ال{token}"]
            infix = _AR_INFIX_PLURALS.get(token)
            if infix:
                variants.extend([infix, f"ال{infix}"])
            if token.endswith("ات") and len(token) >= 5:
                singular = token[:-2] + "ه"
                variants.extend([singular, f"ال{singular}"])
            for variant in variants:
                if len(variant) >= _MIN_STEM_LEN and variant not in extra_stems:
                    extra_stems.append(variant)
        elif resolved == "en" and not token.endswith("s"):
            plural = token + ("es" if token.endswith(("x", "z", "ch", "sh")) else "s")
            if len(plural) >= _MIN_STEM_LEN and plural not in extra_stems:
                extra_stems.append(plural)

    # For re-spaced brand queries ("alahly" → "al ahly") the spaced form must
    # reach BM25 verbatim, but only then: otherwise stopword-filtered words
    # would leak back in via the verbatim copy.
    bm25_parts = [expanded]
    if normalized_query.strip() != cleaned and any(
        token in EN_SPACING_ALIASES for token in cleaned.split()
    ):
        bm25_parts.append(normalized_query)
    bm25_parts.append(" ".join(extra_stems))
    bm25_query = " ".join(part for part in bm25_parts if part)
    terms_by_language[other] = _terms_for(other)

    # Adjacent raw content words become phrases ("شهادات بلادي", "car loan")
    # used for the exact-phrase title/body bonus in group_pages.
    phrases = [
        " ".join(content[i : i + 2])
        for i in range(len(content) - 1)
        if len(content[i]) >= 3 and len(content[i + 1]) >= 3
    ]
    phrases_by_language = {resolved: phrases, other: []}

    return KeywordQuery(
        original_query=query,
        language=resolved,
        effective=True,
        bm25_query=bm25_query,
        terms_by_language=terms_by_language,
        phrases_by_language=phrases_by_language,
    )


def _normalized_text(text: str, language: str) -> str:
    """Normalized haystack so term positions align with normalized terms.

    Arabic snippets come from the normalized text (diacritics/tatweel
    removed) — normalize_arabic substitutes characters 1:1 except for
    diacritics removal, so positions are only reliable within the
    normalized string itself.
    """
    cleaned = WHITESPACE.sub(" ", text).strip()
    return normalize_arabic(cleaned) if language == "ar" else cleaned.lower()


def _verify_query_titles(query: str, grouping_language: str) -> list[tuple[str, str]]:
    """Query variants for exact-title express matching, with their language.

    Spacing aliases are applied so that re-spaced brand words ("alahly" →
    "al ahly") can still match the verbatim title word; stems add coverage
    for loose inflections. Returns (title_variant, language) pairs.
    """
    base = apply_spacing_aliases(query.strip())
    variants = [base]
    if base != query.strip():
        variants.append(query.strip())
    extra: list[str] = []
    for lang in {grouping_language, "ar", "en"}:
        extra.extend(light_stem(token, lang) for token in base.split())
        other = "en" if lang == "ar" else "ar"
        extra.extend(light_stem(token, other) for token in base.split())
    extra = [e for e in extra if e and e not in variants and len(e) >= 3]
    variants.extend(extra)
    # Dedup, keep original order, and mirror the display language so title
    # matching is judged in the language where the query resolves.
    seen: set[str] = set()
    ordered: list[str] = []
    for v in variants:
        if v not in seen:
            seen.add(v)
            ordered.append(v)
    return [(v, grouping_language) for v in ordered]


def _corpus_exact_title_pages(
    verify_variants: list[str],
    language: str,
    index: BM25Index,
) -> dict[str, tuple[IndexedChunk, float]]:
    """Find corpus pages whose title matches a query variant verbatim.

    Matching is done on fully normalized titles with the corporate prefix
    stripped (same `_TITLE_PREFIXES` rules as autocomplete), so "National
    Bank of Egypt - Platinum" matches a page titled "... - Platinum". BM25
    rank never decides who enters the express tier — a body-heavy page can
    never exclude the intended page from it.
    """
    if not verify_variants:
        return {}
    variants: dict[str, str] = {}
    for raw_variant in verify_variants:
        variant = _corpus_title_match_variant(raw_variant, language)
        if variant and variant not in variants:
            variants[variant] = raw_variant

    exact: dict[str, tuple[IndexedChunk, float]] = {}
    for chunk in index.chunks():
        title = _corpus_title_match_variant(chunk.title, chunk.language if chunk.language in {"ar", "en"} else language)
        if not title:
            continue
        match = variants.get(title)
        if match is None:
            continue
        key = canonical_url_key(chunk.url) or chunk.chunk_id
        current = exact.get(key)
        if current is None or current[1] < 0.0:
            exact[key] = (chunk, _TITLE_MATCH_SCORE)
    return exact


def _other_language_title_match(
    variant: str,
    other_language: str,
    index: BM25Index,
) -> bool:
    """Whether an exact-title express page exists for this variant in the
    other language — only then can fill-in grouping boost it, since self-
    language express pages are already handled in the primary language.
    """
    key = _corpus_title_match_variant(variant, other_language)
    if not key:
        return False
    return any(
        _corpus_title_match_variant(c.title, c.language if c.language in {"ar", "en"} else other_language) == key
        for c in index.chunks()
    )


def _corpus_title_match_variant(text: str, language: str) -> str:
    """Normalized key for exact-title matching (prefix stripped, aliases applied)."""
    cleaned = text.strip()
    for prefix in _TITLE_PREFIXES:
        if cleaned.startswith(prefix):
            remainder = cleaned[len(prefix) :].strip()
            # Keep generic remainders ("Home", "ارشادات") as the full string —
            # same rule as autocomplete: they identify the page as-is.
            is_specific = len(remainder) >= 4 and (" " in remainder or "\u0600" <= remainder[0] <= "\u06FF")
            cleaned = remainder if is_specific else cleaned
            break
    lowered = cleaned.lower()
    lowered = apply_spacing_aliases(lowered)
    return normalize_arabic(lowered) if language == "ar" else lowered


def _title_similarity(title: str, terms: list[str], language: str) -> float:
    """Fraction of identifying query tokens found in the normalized title.

    Deliberately ignores frequency — one token appearing once in a title is
    worth as much as it appearing ten times: titles are labels, not prose.
    """
    if not terms:
        return 0.0
    title_haystack = _normalized_text(title, language)
    if not title_haystack:
        return 0.0
    hits = sum(1 for term in terms if term in title_haystack)
    return hits / len(terms)


def _term_coverage(text: str, terms: list[str], language: str) -> float:
    if not terms:
        return 0.0
    haystack = _normalized_text(text, language)
    hits = sum(1 for term in terms if term in haystack)
    return hits / len(terms)


def build_snippet(text: str, terms: list[str], language: str, max_chars: int | None = None) -> str:
    """Sentence-ish window around the first term hit, from normalized text."""
    window = max_chars or settings.keyword_snippet_chars
    haystack = _normalized_text(text, language)
    if not haystack:
        return ""

    hit_pos = -1
    for term in terms:
        pos = haystack.find(term)
        if pos >= 0 and (hit_pos < 0 or pos < hit_pos):
            hit_pos = pos
    if hit_pos < 0:
        return haystack[:window].rsplit(" ", 1)[0] if len(haystack) > window else haystack

    start = max(0, hit_pos - _SNIPPET_TERM_WINDOW)
    end = min(len(haystack), start + window)
    start = max(0, min(start, end - window))
    snippet = haystack[start:end].strip()
    if len(haystack) > end:
        snippet = snippet.rsplit(" ", 1)[0] + "…"
    if start > 0:
        snippet = "…" + snippet.lstrip().split(" ", 1)[-1]
    return snippet


def _title_boosted_score(
    chunk: IndexedChunk,
    score: float,
    terms: list[str],
    language: str,
    phrases: list[str] | None = None,
) -> float:
    """Title-coverage boost + exact-phrase bonus (adjacent raw query words).

    BM25 is bag-of-words: "شهادات بلادي" scores the Belady page and every
    sibling certificate page nearly identically. A verbatim phrase hit in the
    title is strong evidence of the intended page (stretch item 4.5).
    """
    coverage = _term_coverage(chunk.title, terms, language)
    boosted = score * (1.0 + _TITLE_BOOST_WEIGHT * coverage)
    similarity = _title_similarity(chunk.title, _title_match_tokens(terms, language), language)
    boosted *= 1.0 + _TITLE_SIMILARITY_WEIGHT * similarity
    if phrases:
        title_haystack = _normalized_text(chunk.title, language)
        body_haystack = _normalized_text(chunk.text, language)
        for phrase in phrases:
            if phrase in title_haystack:
                boosted *= 1.0 + _TITLE_PHRASE_BONUS
                break
            if phrase in body_haystack:
                boosted *= 1.0 + _BODY_PHRASE_BONUS
                break
    return boosted


def group_pages(
    hits: list[tuple[IndexedChunk, float]],
    *,
    terms: list[str],
    language: str,
    phrases: list[str] | None = None,
    express_pages: dict[str, tuple[IndexedChunk, float]] | None = None,
) -> list[tuple[IndexedChunk, float]]:
    """Best chunk per canonical page, title-boosted, ranked.

    `express_pages` are corpus pages matching the query's exact title — they
    always rank above BM25-boosted newcomers and keep their fixed score.
    """
    best: dict[str, tuple[IndexedChunk, float]] = {}
    for chunk, score in hits:
        key = canonical_url_key(chunk.url) or chunk.chunk_id
        boosted = _title_boosted_score(chunk, score, terms, language, phrases)
        current = best.get(key)
        if current is None or boosted > current[1]:
            best[key] = (chunk, boosted)
    if express_pages:
        for key, pair in express_pages.items():
            best[key] = (pair[0], pair[1])
    return sorted(best.values(), key=lambda pair: pair[1], reverse=True)


def normalize_scores(pairs: list[tuple[IndexedChunk, float]]) -> list[tuple[IndexedChunk, float]]:
    """Min-max normalize a ranked block to (0.05 … 1.0]; single result → 1.0."""
    if not pairs:
        return []
    scores = [score for _, score in pairs]
    low, high = min(scores), max(scores)
    if high <= low:
        return [(chunk, 1.0) for chunk, _ in pairs]
    return [
        (chunk, round(0.05 + 0.95 * (score - low) / (high - low), 3))
        for chunk, score in pairs
    ]


@dataclass(frozen=True)
class TraditionalSearchOutcome:
    results: list[TraditionalResult] = field(default_factory=list)
    total: int = 0
    language: str = "en"
    effective_query: bool = True
    bm25_available: bool = True
    # Set when BM25 found pages but they do not answer the query (another bank,
    # or a single shared generic word): the list is withheld rather than
    # showing keyword noise, and the reason reaches the UI.
    relevance_rejected: bool = False
    abstention_reason: str | None = None


class TraditionalSearchService:
    """BM25-only page search behind the `mode="traditional"` API contract."""

    def __init__(self, bm25_index: BM25Index | None = None) -> None:
        self._bm25_index = bm25_index

    def _get_bm25(self) -> BM25Index | None:
        if self._bm25_index is not None:
            return self._bm25_index if self._bm25_index.size > 0 else None
        if not settings.bm25_enabled:
            return None
        index = get_bm25_index()
        return index if index.size > 0 else None

    def search(
        self,
        query: str,
        language: str = "auto",
        *,
        limit: int | None = None,
        offset: int = 0,
    ) -> TraditionalSearchOutcome:
        page_size = limit or settings.keyword_results_limit
        page_size = max(1, min(page_size, settings.keyword_results_max_limit))
        offset = max(0, offset)

        kw = prepare_keyword_query(query, language)
        if not kw.effective:
            return TraditionalSearchOutcome(
                language=kw.language, effective_query=False, bm25_available=True
            )

        index = self._get_bm25()
        if index is None:
            return TraditionalSearchOutcome(
                language=kw.language, effective_query=True, bm25_available=False
            )

        fetch_k = max(page_size * 4, settings.bm25_top_k)
        primary_terms = kw.terms_by_language.get(kw.language, [])
        other_language = "en" if kw.language == "ar" else "ar"
        other_terms = kw.terms_by_language.get(other_language, [])

        primary_phrases = kw.phrases_by_language.get(kw.language, [])

        # Mixed Arabic/English query: each script's words live only in that
        # language's partition, so the detected language alone dropped the
        # other script ("AlAhly points" vanished from an Arabic-detected
        # query and the results were unrelated). Search both, merge page sets.
        mixed = split_mixed_query(query)
        if mixed:
            candidates = self._mixed_language_candidates(index, mixed, kw, fetch_k)
            verify_variants: list[str] = []
        else:
            primary_hits = index.query(kw.bm25_query, kw.language, fetch_k)
            # Exact-title express tier: scan ALL corpus pages, not just BM25
            # candidates, so the intended page can never be outranked by a
            # body-heavy page merely because it mentions query words more often.
            verify_variants = [
                variant for variant, _ in _verify_query_titles(query, kw.language)
            ]
            express_pages = _corpus_exact_title_pages(
                verify_variants, kw.language, index
            )
            pages = group_pages(
                primary_hits,
                terms=primary_terms,
                language=kw.language,
                phrases=primary_phrases,
                express_pages=express_pages,
            )
            candidates = normalize_scores(pages)

        # Decision #3: fill remaining slots from the other language when the
        # primary language has too few pages. Capped at one window so the
        # fill-in cannot inflate `total` far beyond what the user asked for.
        if not mixed and len(candidates) < settings.keyword_fill_min_results:
            other_hits = index.query(kw.bm25_query, other_language, fetch_k)
            other_verify = [v for v in verify_variants if _other_language_title_match(v, other_language, index)]
            other_express = _corpus_exact_title_pages(other_verify, other_language, index)
            other_pages = group_pages(
                other_hits, terms=other_terms, language=other_language, express_pages=other_express
            )
            candidates.extend(normalize_scores(other_pages[:page_size]))

        # Relevance gate: BM25 matches any indexed word, so "hamada cash" led
        # with cash-mentioning pages and "Banque Misr" with NBE pages. Judge the
        # candidate pages before showing them, including pagination requests.
        relevance_rejected = False
        abstention_reason: str | None = None
        if candidates:
            verdict = assess_evidence(
                query, [chunk for chunk, _ in candidates[: max(page_size, 1) * 2]]
            )
            if not verdict.relevant:
                logger.info(
                    "traditional_search_relevance_rejected",
                    reason=verdict.reason,
                    coverage=round(verdict.coverage, 3),
                    missing=list(verdict.missing),
                    other_bank=verdict.other_bank,
                )
                candidates = []
                relevance_rejected = True
                abstention_reason = verdict.abstention_reason
            else:
                supported = {id(chunk) for chunk in supported_evidence(query, [c for c, _ in candidates])}
                candidates = [(chunk, score) for chunk, score in candidates if id(chunk) in supported]

        total = len(candidates)
        window = candidates[offset : offset + page_size]

        results: list[TraditionalResult] = []
        for chunk, score in window:
            url = chunk.url or ""
            # Hardening: results become clickable hrefs in the UI — only
            # http(s) URLs from the corpus may be rendered as links.
            if not url.startswith(("http://", "https://")):
                continue
            result_language = chunk.language if chunk.language in {"ar", "en"} else kw.language
            terms = kw.terms_by_language.get(result_language, [])
            results.append(
                TraditionalResult(
                    title=chunk.title,
                    url=url,
                    snippet=build_snippet(chunk.text, terms, result_language),
                    score=round(float(score), 3),
                    terms=terms,
                    language=result_language,  # type: ignore[arg-type]
                    category=chunk.category or None,
                    doc_type=chunk.doc_type or None,
                )
            )

        logger.info(
            "traditional_search_completed",
            language=kw.language,
            effective=kw.effective,
            pages=total,
            returned=len(results),
            offset=offset,
            limit=page_size,
        )
        return TraditionalSearchOutcome(
            results=results,
            total=total,
            language=kw.language,
            relevance_rejected=relevance_rejected,
            abstention_reason=abstention_reason,
        )

    def _mixed_language_candidates(
        self,
        index: BM25Index,
        mixed: dict[str, str],
        kw: KeywordQuery,
        fetch_k: int,
    ) -> list[tuple[IndexedChunk, float]]:
        """One normalized page block per script, merged by canonical URL.

        BM25 raw scores are not comparable across language partitions, so each
        block is min-max normalized on its own before the merge. The
        exact-title express tier is built per block from that script's own
        query text ("AlAhly points" → the Al Ahly Points page), which is what
        makes a mixed query find the page its brand words name.
        """
        merged: dict[str, tuple[IndexedChunk, float]] = {}
        for language, part in mixed.items():
            # A script part of pure request filler ("عايز اعرف معلومات عن")
            # has nothing to match lexically: searching it returned unrelated
            # pages that outranked the results the other script names.
            if not has_topic_token(part, language):
                continue
            part_kw = prepare_keyword_query(part, language)
            if not part_kw.effective:
                continue
            hits = index.query(part_kw.bm25_query, language, fetch_k)
            verify_variants = [variant for variant, _ in _verify_query_titles(part, language)]
            express_pages = _corpus_exact_title_pages(verify_variants, language, index)
            pages = group_pages(
                hits,
                terms=part_kw.terms_by_language.get(language, []),
                language=language,
                phrases=part_kw.phrases_by_language.get(language, []),
                express_pages=express_pages,
            )
            weight = 1.0 if language == kw.language else _MIXED_OTHER_SCRIPT_WEIGHT
            for chunk, score in normalize_scores(pages):
                key = canonical_url_key(chunk.url) or chunk.chunk_id
                candidate = (chunk, round(score * weight, 3))
                current = merged.get(key)
                if current is None or candidate[1] > current[1]:
                    merged[key] = candidate
        return sorted(merged.values(), key=lambda pair: pair[1], reverse=True)
