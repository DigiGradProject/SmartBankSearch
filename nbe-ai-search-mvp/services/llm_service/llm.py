import re

import httpx

from shared.config import settings
from shared.logging import get_logger
from services.search_service.keyword_rank import extract_query_terms, keyword_overlap_score

logger = get_logger(__name__)

SYSTEM_PROMPT = """You are an Enterprise AI Search Assistant for the National Bank of Egypt (NBE).

Your role is to answer questions ONLY from the retrieved documents.

You are NOT a chatbot.
You are NOT a financial advisor.
You are a Retrieval-Augmented Generation (RAG) search engine."""

RAG_USER_PROMPT = """========================================================
RETRIEVED DOCUMENTS
========================================================

{context}

========================================================
USER QUESTION
========================================================

Language: {language}

Question:
{query}

========================================================
INTERNAL REASONING (DO NOT OUTPUT)
========================================================

Internally perform these steps:

Step 1.
Determine the user's intent.

Possible intents:
- Exchange Rates
- Certificates
- Savings Accounts
- Current Accounts
- Personal Loans
- Credit Cards
- Corporate Banking
- SME Banking
- Digital Services
- Branches & ATMs
- News
- Offers
- Reports
- FAQ
- Other

Step 2.
Identify which retrieved document(s) are relevant.

Step 3.
Ignore unrelated documents completely.

Step 4.
Extract only explicit facts.

Step 5.
Never infer or guess missing information.

Step 6.
If the retrieved documents are insufficient,
return exactly:

NO_ANSWER

========================================================
OUTPUT FORMAT
========================================================

Always return your answer using this structure:

### Answer

<direct answer>

### Key Information

- ...
- ...
- ...

### Source

- <Document Title>

========================================================
RULES
========================================================

- Use ONLY the retrieved documents.
- Never use external knowledge.
- Never invent facts.
- Never hallucinate.
- Preserve numbers exactly.
- Preserve percentages exactly.
- Preserve currency values exactly.
- Preserve product names exactly.
- Keep dates exactly as written.
- Ignore conflicting low-relevance documents.
- If two documents conflict, prefer the highest ranked one.
- Respond in the same language as the user's question.
- Do NOT say:
    "According to the context"
    "Based on the provided information"
    "As an AI"
    "I cannot provide financial advice"

========================================================
SPECIAL CASES
========================================================

If the question asks for exchange rates:

Return

### Currency
...

### Buying Rate
...

### Selling Rate
...

### Last Updated
...

### Source
...

--------------------------------------------

If the question asks about a banking product:

Return

### Product
...

### Summary
...

### Features

- ...
- ...

### Eligibility

- ...

### Required Documents

- ...

### Fees / Interest

...

### Source

...

--------------------------------------------

If the question asks about branches:

Return

### Branch

...

### Address

...

### Working Hours

...

### Services

...

### Source

...

========================================================
FINAL ANSWER
========================================================"""


INFO_QUERY = re.compile(
    r"(انواع|ما هي|types of|what are|قائمة|تصنيف|اشرح|شرح)",
    re.IGNORECASE,
)

# Yield/interest questions quote percentages, exchange-rate questions quote
# currency buy/sell values. Both mention a "rate", so the percent-only evidence
# rule below must not be applied to an exchange-rate query: its table has no
# "%" at all, so the English fallback abstained on "exchange rates" while the
# Arabic "سعر الصرف" (which contains no yield word) answered from the same page.
EXCHANGE_RATE_QUERY = re.compile(
    r"("
    r"exchange\s*rates?|currency\s*(rates?|converter)|foreign\s*currency|"
    r"سعر\s*الصرف|اسعار\s*الصرف|أسعار\s*الصرف|تحويل\s*العملات|العملات\s*الاجنبيه"
    r")",
    re.IGNORECASE,
)
YIELD_RATE_QUERY = re.compile(r"(عائد|فايده|فائدة|interest|yield|rate)", re.IGNORECASE)

REFUSAL_PATTERNS = re.compile(
    r"("
    r"NO_ANSWER|"
    r"لا أجد|لا يوجد|غير موجود|"
    r"لا أستطيع|لا استطيع|لا يمكنني|لا يمكننى|"
    r"معلومات شخصية|نصيحة مالية|استشارة مالية|"
    r"does not contain|cannot find|can't find|not mentioned|no information|"
    r"cannot provide|can't provide|personal (or|and)? financial|"
    r"financial advice|I (cannot|can't|am unable to)"
    r")",
    re.IGNORECASE,
)

COMPLEX_QUERY = re.compile(
    r"("
    r"قارن|مقارنة|الفرق|لماذا|ازاي|إزاي|اشرح|شرح|"
    r"شروط|متطلبات|خطوات|كيف|"
    r"compare|difference|why|explain|how to|requirements|steps"
    r")",
    re.IGNORECASE,
)

THINK_BLOCK = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)


# Filler words carry no topical signal, yet page intros contain them verbatim
# ("... enable customers to know more information about NBE products ..."),
# so counting them made an off-topic page outrank the page actually asked
# about: "information about AlAhly points" was answered from the Al Ahly
# WhatsApp page because it happens to list "Al-Ahly Points & Offers".
GENERIC_QUERY_TERMS = frozenset(
    {
        "need", "want", "wanna", "know", "information", "info", "about",
        "tell", "give", "show", "please", "can", "could", "you", "your",
        "what", "which", "who", "how", "does", "did", "are", "was", "were",
        "the", "and", "for", "with", "any", "there", "this", "that",
    }
)

# A context block starts with the chunk's page title, so a term in the leading
# window names the page while a term elsewhere in the body is only a mention.
TITLE_EVIDENCE_CHARS = 80
TITLE_EVIDENCE_WEIGHT = 0.5


class LLMService:
    def __init__(self) -> None:
        self.base_url = settings.ollama_base_url.rstrip("/")
        self.tier1_model = settings.ollama_model
        self.tier2_model = settings.ollama_model_tier2

    async def health(self) -> str:
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                response = await client.get(f"{self.base_url}/api/tags")
                if response.status_code == 200:
                    return "ok"
        except Exception:
            pass
        return "degraded" if settings.llm_fallback_enabled else "down"

    def _select_model(self, query: str) -> str:
        if settings.llm_tier2_enabled and (COMPLEX_QUERY.search(query) or len(query.strip()) > 120):
            return self.tier2_model
        return self.tier1_model

    async def generate_answer(self, query: str, context: str, language: str) -> tuple[str | None, float]:
        primary = self._select_model(query)
        answer, confidence = await self._generate_with_model(primary, query, context, language)
        if answer:
            return answer, confidence

        # Escalate to tier-2 when tier-1 abstains/refuses and models differ.
        if (
            self._tier2_enabled()
            and primary == self.tier1_model
            and self.tier2_model != self.tier1_model
        ):
            logger.info("llm_escalate_tier2", from_model=primary, to_model=self.tier2_model)
            answer, confidence = await self._generate_with_model(
                self.tier2_model, query, context, language, timeout=self._timeout()
            )
            if answer:
                return answer, min(0.85, confidence + 0.05)

        if settings.llm_fallback_enabled:
            return self._fallback_answer(query, context, language), 0.55
        return None, 0.0

    # Hybrid RAG call-scoped overrides (set by HybridPageSearchService around
    # its generate call, restored after — see hybrid_pages._generate_with_hybrid_prompt).
    # Default getters keep AI mode's exact behavior; without the hybrid budget a
    # slow Ollama burns 2×90s (tier1+tier2) and the UI proxy cuts the connection
    # before the backend answers (live incident, 2026-10-09).
    def _timeout(self) -> float:
        return getattr(self, "hybrid_broad_answer", False) and settings.hybrid_llm_timeout_seconds or settings.llm_timeout_seconds

    def _tier2_enabled(self) -> bool:
        if getattr(self, "hybrid_broad_answer", False):
            return settings.hybrid_llm_tier2_enabled
        return settings.llm_tier2_enabled

    def _build_prompt(self, query: str, context: str, language: str) -> str:
        prompt = RAG_USER_PROMPT.format(context=context, language=language, query=query)
        # Hybrid RAG override (mirrored in HybridRAGVariants below): for broad
        # rate queries the single-currency template made answers USD-only while
        # the context carries the whole rate table. Listed here so the special
        # case lives beside the prompt it modifies.
        if getattr(self, "hybrid_broad_answer", False):
            prompt = prompt.replace(
                "If the question asks for exchange rates:\n\nReturn\n\n### Currency\n...\n\n### Buying Rate\n...\n\n### Selling Rate\n...\n\n### Last Updated\n...\n\n### Source\n...",
                "If the question asks for exchange rates and the retrieved rate\ntable lists more than one currency, return the full table as\n\n### Answer\n\n- <Currency> — Buy <x> / Sell <y>  (one line per currency)\n\nplus\n\n### Last Updated\n\n<latest update timestamp from the table>\n\nOnly use the narrower single-currency template when the question\nnames exactly one currency.",
            )
        return prompt

    async def _generate_with_model(
        self,
        model: str,
        query: str,
        context: str,
        language: str,
        *,
        timeout: float | None = None,
    ) -> tuple[str | None, float]:
        prompt = self._build_prompt(query, context, language)
        try:
            async with httpx.AsyncClient(timeout=timeout if timeout is not None else settings.llm_timeout_seconds) as client:
                response = await client.post(
                    f"{self.base_url}/api/generate",
                    json={
                        "model": model,
                        "system": SYSTEM_PROMPT,
                        "prompt": prompt,
                        "stream": False,
                        "think": False,
                        "options": {"temperature": 0.1},
                    },
                )
                response.raise_for_status()
                payload = response.json()
                answer = self._clean_answer((payload.get("response") or "").strip())
                if not answer or self._is_refusal(answer):
                    return None, 0.0
                return answer, 0.78 if model == self.tier1_model else 0.82
        except Exception as exc:
            logger.warning("ollama_generate_failed", model=model, error=str(exc))
            return None, 0.0

    def _clean_answer(self, answer: str) -> str:
        cleaned = THINK_BLOCK.sub("", answer).strip()
        return cleaned

    def _is_refusal(self, answer: str) -> bool:
        return bool(REFUSAL_PATTERNS.search(answer))

    def _fallback_answer(self, query: str, context: str, language: str) -> str | None:
        from shared.document_quality import is_menu_heavy_text

        snippets = re.findall(r"\[\d+\]\s*(.+?)(?=\n\n\[|\Z)", context, re.DOTALL)
        if not snippets:
            return None

        query_terms = extract_query_terms(query, language)
        if not query_terms and language == "ar":
            query_terms = extract_query_terms(query, "ar")
        elif not query_terms:
            query_terms = [term.lower() for term in re.findall(r"\w+", query) if len(term) > 2]

        # Score on topical terms only, and let title coverage weigh more than a
        # passing body mention. The context is already in retrieval-rank order,
        # so equal evidence keeps the better-ranked page (index tiebreak).
        #
        # A mixed-script query gets one term set per script and keeps the
        # stronger match: the cited evidence for "معلومات عن AlAhly points" may
        # be the English page (where Arabic terms can never match, and the
        # other way round), so scoring against a single script abstained even
        # though a citable source existed.
        other_language = "en" if language == "ar" else "ar"
        term_sets: list[tuple[str, list[str]]] = []
        for term_language, terms in (
            (language, query_terms),
            (other_language, extract_query_terms(query, other_language)),
        ):
            if not terms:
                continue
            match_terms = [t for t in terms if t not in GENERIC_QUERY_TERMS] or terms
            term_sets.append((term_language, match_terms))
        if not term_sets:
            return None

        def _evidence(index: int, snippet: str) -> float:
            return max(
                keyword_overlap_score(snippet, terms, term_language)
                + TITLE_EVIDENCE_WEIGHT
                * keyword_overlap_score(snippet[:TITLE_EVIDENCE_CHARS], terms, term_language)
                for term_language, terms in term_sets
            )

        ranked = sorted(
            enumerate(snippets),
            key=lambda item: (-_evidence(item[0], item[1]), item[0]),
        )
        for _, candidate in ranked[:3]:
            best = candidate.strip()
            if not best or is_menu_heavy_text(best):
                continue
            best_overlap = max(
                keyword_overlap_score(best, terms, term_language)
                for term_language, terms in term_sets
            )
            min_overlap = 0.2 if INFO_QUERY.search(query) else 0.34
            if best_overlap < min_overlap:
                continue
            # Rate/yield questions need an actual number in evidence — never dump
            # menus. Exchange-rate tables carry currency values instead of
            # percentages, so they only need a numeric rate.
            if EXCHANGE_RATE_QUERY.search(query):
                if not re.search(r"\d+(?:[.,]\d+)?", best):
                    continue
            elif YIELD_RATE_QUERY.search(query):
                if not re.search(r"\d+\s*[٪%]", best):
                    continue
            prefix = (
                "بناءً على محتوى موقع البنك الأهلي المصري:"
                if language == "ar"
                else "Based on NBE website content:"
            )
            return f"{prefix} {best[:700]}"
        return None
