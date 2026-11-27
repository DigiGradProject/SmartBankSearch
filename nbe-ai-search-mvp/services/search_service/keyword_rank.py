import re
from dataclasses import replace

from ingestion.embedding.vector_store import RetrievedChunk
from shared.arabic_normalize import normalize_arabic

ARABIC_TERM = re.compile(r"[\u0600-\u06FF]{2,}")
ENGLISH_TERM = re.compile(r"[a-zA-Z]{3,}")
ARABIC_SCRIPT = re.compile(r"[\u0600-\u06FF]")
LATIN_SCRIPT = re.compile(r"[a-zA-Z]")

# Compound brand words users type without the space the corpus uses
# ("alahly points" vs page title "Al Ahly points"). Whole-token BM25 can
# never bridge that, so normalize the spacing at query time. Keys are
# word-bounded Latin; applying this to Arabic text is a no-op.
EN_SPACING_ALIASES = {
    "alahly": "al ahly",
    "alahli": "al ahli",
    "alahlly": "al ahly",
}

_SPACING_ALIAS_RE = re.compile(
    r"\b(?:" + "|".join(EN_SPACING_ALIASES) + r")\b", re.IGNORECASE
)


def apply_spacing_aliases(text: str) -> str:
    """Re-space common compound brand words ("alahly" → "al ahly")."""
    return _SPACING_ALIAS_RE.sub(
        lambda match: EN_SPACING_ALIASES[match.group(0).lower()], text
    )

TERM_ALIASES = {
    "انواع": "شهادات",
    "الشهادات": "شهادات",
    "البنكيه": "بنكي",
    "بنكية": "بنكي",
    "بلادي": "بلادى",
    "بلاد": "بلادى",
    "الدولار": "دولار",
    "الامريكي": "امريكي",
    "الأمريكي": "امريكي",
    "سنوات": "سنه",
    "سنة": "سنه",
    "شهاده": "شهادة",
    "اشتري": "شراء",
    "عايز": "شراء",
    "عاوز": "شراء",
}


def extract_query_terms(query: str, language: str) -> list[str]:
    if language == "ar":
        terms = ARABIC_TERM.findall(normalize_arabic(query))
    else:
        terms = [term.lower() for term in ENGLISH_TERM.findall(apply_spacing_aliases(query).lower())]

    normalized: list[str] = []
    for term in terms:
        mapped = TERM_ALIASES.get(term, term)
        if len(mapped) >= 2 and mapped not in normalized:
            normalized.append(mapped)
    return normalized


# Request/filler words that name no topic. A script part built only from them
# cannot find anything relevant — "عايز اعرف معلومات عن" beside "AlAhly
# points" matched investment-certificate pages on the word "معلومات" alone.
REQUEST_FILLER_TERMS = frozenset(
    {
        # English
        "need", "want", "know", "information", "info", "about", "tell",
        "show", "give", "please", "more", "can", "could", "you", "your",
        "what", "which", "who", "how", "the", "and", "for", "with", "any",
        "there", "this", "that", "of", "is", "are", "do", "i", "me", "my",
        # Arabic (normalized: أ/إ→ا, ة→ه, ى→ي)
        "عايز", "عاوز", "اريد", "اعرف", "معلومات", "ابحث", "ممكن", "لو",
        "سمحت", "برجاء", "هل", "ما", "ماذا", "عن", "في", "من", "الي",
        "علي", "انا", "لي", "كل", "شي", "حاجه", "هو", "هي", "او", "و",
        "ثم",
    }
)


def has_topic_token(text: str, language: str) -> bool:
    """True when a script part carries at least one topic-bearing word."""
    tokens = (
        ARABIC_TERM.findall(normalize_arabic(text))
        if language == "ar"
        else re.findall(r"[a-zA-Z]+", text.lower())
    )
    return any(token not in REQUEST_FILLER_TERMS for token in tokens)


def split_mixed_query(query: str) -> dict[str, str]:
    """Split a mixed Arabic/English query into one text per script.

    The corpus (BM25 index and dense collection) is partitioned per language,
    so a single detected language silently drops the other script's words: for
    "معلومات عن AlAhly points" the brand name never reached an Arabic-detected
    query, leaving only loosely-related pages. Each part keeps that script's
    tokens only, so it can run through the existing per-language prep
    (stopwords, stems, synonyms) unchanged.

    Returns {} for the usual single-script query.
    """
    if not (ARABIC_SCRIPT.search(query) and LATIN_SCRIPT.search(query)):
        return {}
    arabic_part = " ".join(ARABIC_TERM.findall(normalize_arabic(query)))
    # Any length ("al" in "Al Ahly" is 2 chars): dropping short tokens would
    # break exact-title matching against the corpus's spaced brand names.
    english_part = " ".join(re.findall(r"[a-zA-Z]+", apply_spacing_aliases(query).lower()))
    if not arabic_part or not english_part:
        return {}
    return {"ar": arabic_part, "en": english_part}


def keyword_overlap_score(chunk_text: str, terms: list[str], language: str) -> float:
    if not terms:
        return 0.0

    haystack = normalize_arabic(chunk_text) if language == "ar" else chunk_text.lower()
    hits = sum(1 for term in terms if term in haystack)
    return hits / len(terms)


def rerank_chunks(chunks: list[RetrievedChunk], query: str, language: str) -> list[RetrievedChunk]:
    terms = extract_query_terms(query, language)
    if not terms:
        return chunks

    boosted: list[RetrievedChunk] = []
    for chunk in chunks:
        overlap = keyword_overlap_score(chunk.text, terms, language)
        boosted_score = min(1.0, chunk.score + overlap * 0.35)
        boosted.append(replace(chunk, score=boosted_score))

    return sorted(boosted, key=lambda item: item.score, reverse=True)
