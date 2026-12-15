"""Unit tests for SemanticCacheService and LLMService extensions."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from app.config import settings
from app.services.cache_service import SemanticCacheService
from app.services.db_service import DatabaseService
from app.services.llm_service import INSUFFICIENT_CONTEXT_MESSAGE, LLMService


def _normalize(vec: list[float]) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32)
    return arr / np.linalg.norm(arr)


def test_semantic_cache_hit_and_scope_isolation(tmp_path):
    db = DatabaseService(db_path=tmp_path / "cache_test.db")
    db.init_db()
    cache = SemanticCacheService(db=db)

    assert cache.make_scope_key(None) == "__all__"
    assert cache.make_scope_key([]) == "__all__"
    assert cache.make_scope_key(["doc2", "doc1", "doc2"]) == "doc1,doc2"

    scope_doc1 = cache.make_scope_key(["doc1"])
    scope_doc2 = cache.make_scope_key(["doc2"])

    base_vec = _normalize([1.0, 0.0, 0.0, 0.0])
    near_vec = _normalize([0.99, 0.05, 0.0, 0.0])  # cos ~ 0.9987 >= 0.95
    ortho_vec = _normalize([0.0, 1.0, 0.0, 0.0])

    sources = [{"page": 2, "snippet": "Revenue was $10M.", "score": 0.92}]
    cache.set_cached_answer(
        scope_key=scope_doc1,
        query_text="What was the revenue?",
        query_vector=base_vec,
        answer="The revenue was $10M.",
        sources=sources,
    )

    hit = cache.get_cached_answer(scope_doc1, near_vec)
    assert hit is not None
    assert hit["answer"] == "The revenue was $10M."
    assert hit["sources"] == sources
    assert hit["similarity"] >= settings.SEMANTIC_CACHE_THRESHOLD

    assert cache.get_cached_answer(scope_doc2, near_vec) is None
    assert cache.get_cached_answer(scope_doc1, ortho_vec) is None

    db.invalidate_cache_for_document("doc1")
    assert cache.get_cached_answer(scope_doc1, near_vec) is None

    # Multi-doc scope must also invalidate when one member doc is deleted, without touching unrelated scopes
    scope_multi = cache.make_scope_key(["doc2", "doc1"])
    cache.set_cached_answer(scope_multi, "Combined?", base_vec, "Combined answer.", [])
    cache.set_cached_answer(scope_doc2, "Doc2 only?", base_vec, "Doc2 answer.", [])
    assert cache.get_cached_answer(scope_multi, near_vec) is not None
    db.invalidate_cache_for_document("doc1")
    assert cache.get_cached_answer(scope_multi, near_vec) is None
    assert cache.get_cached_answer(scope_doc2, near_vec) is not None

    db.close()


def test_semantic_cache_ttl_expiration(tmp_path, monkeypatch):
    db = DatabaseService(db_path=tmp_path / "cache_ttl.db")
    db.init_db()
    cache = SemanticCacheService(db=db)

    scope = cache.make_scope_key(["doc1"])
    vec = _normalize([1.0, 0.0, 0.0])
    cache.set_cached_answer(
        scope_key=scope,
        query_text="Summary?",
        query_vector=vec,
        answer="Cached summary.",
        sources=[],
    )

    assert cache.get_cached_answer(scope, vec) is not None

    future_time = 10_000_000_000.0
    monkeypatch.setattr("app.services.cache_service.time.time", lambda: future_time)
    assert cache.get_cached_answer(scope, vec) is None

    db.close()


def test_rewrite_query_with_history(monkeypatch):
    service = LLMService(api_key="test-key", model_name="gemini-2.5-flash")
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(
        text="What is the revenue of Acme Corp?"
    )
    monkeypatch.setattr(service, "_get_client", lambda: mock_client)

    history = [
        {"role": "user", "content": "Tell me about Acme Corp."},
        {"role": "assistant", "content": "Acme Corp is a manufacturing company."},
    ]
    rewritten = service.rewrite_query("What is its revenue?", history)
    assert rewritten == "What is the revenue of Acme Corp?"
    mock_client.models.generate_content.assert_called_once()

    # Empty history must return original question without calling Gemini
    mock_client.models.generate_content.reset_mock()
    assert service.rewrite_query("  What is its revenue?  ", []) == "What is its revenue?"
    mock_client.models.generate_content.assert_not_called()

    # Exception during rewrite falls back to original stripped question
    mock_client.models.generate_content.side_effect = RuntimeError("API error")
    assert service.rewrite_query("  What is its revenue?  ", history) == "What is its revenue?"


def test_build_prompt_includes_recent_history_before_context():
    service = LLMService(api_key="test-key", model_name="gemini-2.5-flash")
    history = [
        {"role": "user", "content": "Turn 1"},
        {"role": "assistant", "content": "Turn 2"},
        {"role": "user", "content": "Turn 3"},
        {"role": "assistant", "content": "Turn 4"},
        {"role": "user", "content": "Turn 5"},
    ]
    chunks = [{"page": 1, "snippet": "Important fact."}]

    prompt = service.build_prompt("Follow-up?", chunks, history=history)
    assert "Turn 1" not in prompt
    assert "Turn 2" in prompt
    assert "Turn 5" in prompt
    assert prompt.index("Turn 5") < prompt.index("<context>")
    assert "Important fact." in prompt


def test_stream_answer_yields_chunks(monkeypatch):
    service = LLMService(api_key="test-key", model_name="gemini-2.5-flash")
    mock_client = MagicMock()
    mock_client.models.generate_content_stream.return_value = iter(
        [
            SimpleNamespace(text="First part "),
            SimpleNamespace(text=""),
            SimpleNamespace(text=None),
            SimpleNamespace(text="second part."),
        ]
    )
    monkeypatch.setattr(service, "_get_client", lambda: mock_client)

    chunks = [{"page": 1, "snippet": "Document snippet."}]
    output = list(service.stream_answer("What does it say?", chunks))
    assert output == ["First part ", "second part."]
    mock_client.models.generate_content_stream.assert_called_once()


def test_stream_answer_handles_empty_context_and_errors(monkeypatch):
    service = LLMService(api_key="test-key", model_name="gemini-2.5-flash")
    assert list(service.stream_answer("Question?", [])) == [INSUFFICIENT_CONTEXT_MESSAGE]

    mock_client = MagicMock()
    mock_client.models.generate_content_stream.side_effect = Exception("429 RESOURCE_EXHAUSTED")
    monkeypatch.setattr(service, "_get_client", lambda: mock_client)

    with pytest.raises(RuntimeError, match="rate limit or quota exceeded"):
        list(service.stream_answer("Question?", [{"page": 1, "snippet": "Text"}]))


def test_generate_answer_with_history_and_error_mapping(monkeypatch):
    service = LLMService(api_key="test-key", model_name="gemini-2.5-flash")
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = SimpleNamespace(text="Grounded answer.")
    monkeypatch.setattr(service, "_get_client", lambda: mock_client)

    history = [{"role": "user", "content": "Prior turn"}]
    answer = service.generate_answer(
        "Follow-up?",
        [{"page": 2, "snippet": "Fact"}],
        history=history,
    )
    assert answer == "Grounded answer."
    sent_prompt = mock_client.models.generate_content.call_args.kwargs["contents"]
    assert "Prior turn" in sent_prompt
    assert sent_prompt.index("Prior turn") < sent_prompt.index("<context>")

    mock_client.models.generate_content.side_effect = Exception("Invalid API key provided")
    with pytest.raises(RuntimeError, match="authentication failed"):
        service.generate_answer("Follow-up?", [{"page": 2, "snippet": "Fact"}])
