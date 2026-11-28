"""Progressive transport: early gated pages, final answer, and cancellation."""
import asyncio
import json
from dataclasses import replace

import pytest

from services.api import main as api
from services.search_service.hybrid_pages import HybridPagesOutcome
from shared.schemas import SearchRequest, TraditionalResult


@pytest.mark.parametrize('failure', [False, True])
def test_stream_yields_pages_before_answer_and_preserves_them(monkeypatch, failure):
    async def scenario():
        release = asyncio.Event()
        page = TraditionalResult(title='Current account', url='https://www.nbe.com.eg/account',
                                 snippet='Account details', score=1.0, terms=[], language='en')
        preview = HybridPagesOutcome(results=[page], total=1)

        async def fake_search(*args, on_results, **kwargs):
            on_results(preview)
            await release.wait()
            return replace(preview, answer=None if failure else 'Account details',
                           generation_error=failure, answer_confidence=0.8)

        monkeypatch.setattr(api.hybrid_page_search, 'search_with_answer', fake_search)
        monkeypatch.setattr(api, 'build_autocomplete', lambda *a, **k: [])
        monkeypatch.setattr(api, '_log_hybrid_event', lambda *a: None)
        response = await api.search_stream(SearchRequest(query='current account', mode='hybrid'))
        iterator = response.body_iterator
        first = json.loads(await asyncio.wait_for(anext(iterator), 1))
        assert first['type'] == 'results'
        assert first['data']['results'][0]['url'] == page.url
        release.set()
        final = json.loads(await anext(iterator))
        assert final['type'] == 'complete'
        assert final['data']['results'] == first['data']['results']
        assert bool(final['data']['answer']) is not failure
        await iterator.aclose()

    asyncio.run(scenario())


def test_disconnect_cancels_answer_task(monkeypatch):
    async def scenario():
        cancelled = asyncio.Event()

        async def fake_search(*args, on_results, **kwargs):
            on_results(HybridPagesOutcome())
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        monkeypatch.setattr(api.hybrid_page_search, 'search_with_answer', fake_search)
        response = await api.search_stream(SearchRequest(query='current account', mode='hybrid'))
        await anext(response.body_iterator)
        await response.body_iterator.aclose()
        assert cancelled.is_set()

    asyncio.run(scenario())
