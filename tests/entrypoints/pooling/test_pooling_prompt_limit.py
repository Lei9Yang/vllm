# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests that VLLM_MAX_COMPLETION_PROMPTS is enforced on pooling/scoring routes.

The fan-out bound was originally only applied to /v1/completions
(CVE-2026-73559). These tests verify it is now also enforced on
/v1/embeddings, /v2/embed, /score, /rerank, /pooling, and /classify
request models.
"""

from typing import get_args

import pytest
from pydantic import TypeAdapter

from vllm import envs
from vllm.entrypoints.pooling.classify.protocol import (
    ClassificationCompletionRequest,
)
from vllm.entrypoints.pooling.embed.protocol import (
    CohereEmbedRequest,
    EmbeddingBatchChatInputRequest,
    EmbeddingBatchChatRequest,
    EmbeddingChatInputRequest,
    EmbeddingChatRequest,
    EmbeddingRequest,
)
from vllm.entrypoints.pooling.pooling.protocol import (
    IOProcessorRequest,
    PoolingCompletionRequest,
)
from vllm.entrypoints.pooling.scoring.protocol import (
    RerankRequest,
    ScoreQueriesDocumentsRequest,
    ScoreQueriesItemsRequest,
    ScoreTextRequest,
)
from vllm.entrypoints.serve.exception_handling.error_response import (
    create_error_response,
)
from vllm.exceptions import VLLMValidationError


def _clear_envs_cache():
    if hasattr(envs.__getattr__, "cache_clear"):
        envs.__getattr__.cache_clear()


class TestScoringPromptLimit:
    """Scoring and rerank request models reject oversized lists."""

    def test_score_documents_rejected(self, monkeypatch):
        monkeypatch.setenv("VLLM_MAX_COMPLETION_PROMPTS", "5")
        _clear_envs_cache()

        with pytest.raises(VLLMValidationError, match="documents list length"):
            ScoreQueriesDocumentsRequest(model="m", queries=["q"], documents=["d"] * 10)

    def test_score_documents_within_limit(self, monkeypatch):
        monkeypatch.setenv("VLLM_MAX_COMPLETION_PROMPTS", "5")
        _clear_envs_cache()

        req = ScoreQueriesDocumentsRequest(
            model="m", queries=["q"], documents=["d"] * 5
        )
        assert req.documents == ["d"] * 5

    def test_score_items_rejected(self, monkeypatch):
        monkeypatch.setenv("VLLM_MAX_COMPLETION_PROMPTS", "5")
        _clear_envs_cache()

        with pytest.raises(VLLMValidationError, match="items list length"):
            ScoreQueriesItemsRequest(model="m", queries=["q"], items=["d"] * 10)

    def test_score_text_2_rejected(self, monkeypatch):
        monkeypatch.setenv("VLLM_MAX_COMPLETION_PROMPTS", "5")
        _clear_envs_cache()

        with pytest.raises(VLLMValidationError, match="text_2 list length"):
            ScoreTextRequest(model="m", text_1="q", text_2=["d"] * 10)

    def test_rerank_documents_rejected(self, monkeypatch):
        monkeypatch.setenv("VLLM_MAX_COMPLETION_PROMPTS", "5")
        _clear_envs_cache()

        with pytest.raises(VLLMValidationError, match="documents list length"):
            RerankRequest(model="m", query="q", documents=["d"] * 10)

    def test_rerank_within_limit(self, monkeypatch):
        monkeypatch.setenv("VLLM_MAX_COMPLETION_PROMPTS", "5")
        _clear_envs_cache()

        req = RerankRequest(model="m", query="q", documents=["d"] * 5)
        assert len(req.documents) == 5

    def test_scalar_input_unaffected(self, monkeypatch):
        monkeypatch.setenv("VLLM_MAX_COMPLETION_PROMPTS", "5")
        _clear_envs_cache()

        req = RerankRequest(model="m", query="q", documents="single doc")
        assert req.documents == "single doc"


class TestPoolingPromptLimit:
    """PoolingCompletionRequest rejects oversized input lists."""

    def test_string_list_rejected(self, monkeypatch):
        monkeypatch.setenv("VLLM_MAX_COMPLETION_PROMPTS", "5")
        _clear_envs_cache()

        with pytest.raises(VLLMValidationError, match="input list length"):
            PoolingCompletionRequest(model="m", input=["x"] * 10)

    def test_token_id_lists_rejected(self, monkeypatch):
        monkeypatch.setenv("VLLM_MAX_COMPLETION_PROMPTS", "5")
        _clear_envs_cache()

        with pytest.raises(VLLMValidationError, match="input list length"):
            PoolingCompletionRequest(model="m", input=[[1]] * 10)

    def test_single_token_id_list_unaffected(self, monkeypatch):
        monkeypatch.setenv("VLLM_MAX_COMPLETION_PROMPTS", "5")
        _clear_envs_cache()

        req = PoolingCompletionRequest(model="m", input=[1, 2, 3, 4, 5, 6])
        assert req.input == [1, 2, 3, 4, 5, 6]

    def test_within_limit_accepted(self, monkeypatch):
        monkeypatch.setenv("VLLM_MAX_COMPLETION_PROMPTS", "5")
        _clear_envs_cache()

        req = PoolingCompletionRequest(model="m", input=["x"] * 5)
        assert len(req.input) == 5

    def test_scalar_string_unaffected(self, monkeypatch):
        monkeypatch.setenv("VLLM_MAX_COMPLETION_PROMPTS", "5")
        _clear_envs_cache()

        req = PoolingCompletionRequest(model="m", input="hello world")
        assert req.input == "hello world"


def test_prompt_limit_preserves_plugin_defined_payload(monkeypatch):
    monkeypatch.setenv("VLLM_MAX_COMPLETION_PROMPTS", "5")
    _clear_envs_cache()
    payload = ["x"] * 10

    request = IOProcessorRequest[list[str]](model="m", data=payload)

    assert request.data == payload


class TestClassifyPromptLimit:
    """ClassificationCompletionRequest rejects oversized input lists."""

    def test_input_list_rejected(self, monkeypatch):
        monkeypatch.setenv("VLLM_MAX_COMPLETION_PROMPTS", "5")
        _clear_envs_cache()

        with pytest.raises(VLLMValidationError, match="input list length"):
            ClassificationCompletionRequest(model="m", input=["x"] * 10)

    def test_within_limit_accepted(self, monkeypatch):
        monkeypatch.setenv("VLLM_MAX_COMPLETION_PROMPTS", "5")
        _clear_envs_cache()

        req = ClassificationCompletionRequest(model="m", input=["x"] * 5)
        assert len(req.input) == 5


class TestEmbeddingPromptLimit:
    """/v1/embeddings and /v2/embed request models reject oversized batches."""

    def test_batch_chat_messages_rejected(self, monkeypatch):
        monkeypatch.setenv("VLLM_MAX_COMPLETION_PROMPTS", "5")
        _clear_envs_cache()
        conv = [{"role": "user", "content": "a"}]

        with pytest.raises(
            VLLMValidationError, match="messages list length"
        ) as exc_info:
            TypeAdapter(EmbeddingRequest).validate_python(
                {"model": "m", "messages": [conv] * 10}
            )
        assert exc_info.value.parameter == "messages"
        err_resp = create_error_response(exc_info.value)
        assert err_resp.error.code == 400
        assert err_resp.error.param == "messages"

    def test_batch_chat_messages_direct_rejected(self, monkeypatch):
        monkeypatch.setenv("VLLM_MAX_COMPLETION_PROMPTS", "5")
        _clear_envs_cache()
        conv = [{"role": "user", "content": "a"}]

        with pytest.raises(VLLMValidationError, match="messages list length"):
            EmbeddingBatchChatRequest(model="m", messages=[conv] * 10)

    def test_batch_chat_messages_within_limit_accepted(self, monkeypatch):
        monkeypatch.setenv("VLLM_MAX_COMPLETION_PROMPTS", "5")
        _clear_envs_cache()
        conv = [{"role": "user", "content": "a"}]

        req = TypeAdapter(EmbeddingRequest).validate_python(
            {"model": "m", "messages": [conv] * 5}
        )
        assert isinstance(req, EmbeddingBatchChatRequest)
        assert len(req.messages) == 5

    def test_batch_chat_input_rejected(self, monkeypatch):
        monkeypatch.setenv("VLLM_MAX_COMPLETION_PROMPTS", "5")
        _clear_envs_cache()
        conv = [{"role": "user", "content": "a"}]

        with pytest.raises(VLLMValidationError, match="input list length") as exc_info:
            TypeAdapter(EmbeddingRequest).validate_python(
                {"model": "m", "input": [conv] * 10}
            )
        assert exc_info.value.parameter == "input"

        with pytest.raises(VLLMValidationError, match="input list length"):
            EmbeddingBatchChatInputRequest.model_validate(
                {"model": "m", "input": [conv] * 10}
            )

    def test_batch_chat_input_within_limit_accepted(self, monkeypatch):
        monkeypatch.setenv("VLLM_MAX_COMPLETION_PROMPTS", "5")
        _clear_envs_cache()
        conv = [{"role": "user", "content": "a"}]

        req = TypeAdapter(EmbeddingRequest).validate_python(
            {"model": "m", "input": [conv] * 5}
        )
        assert isinstance(req, EmbeddingBatchChatInputRequest)
        assert len(req.messages) == 5

    def test_single_multi_turn_conversation_unaffected(self, monkeypatch):
        monkeypatch.setenv("VLLM_MAX_COMPLETION_PROMPTS", "5")
        _clear_envs_cache()
        turns = [{"role": "user", "content": f"turn {i}"} for i in range(10)]

        req_messages = TypeAdapter(EmbeddingRequest).validate_python(
            {"model": "m", "messages": turns}
        )
        assert isinstance(req_messages, EmbeddingChatRequest)
        assert len(req_messages.messages) == 10

        req_input = TypeAdapter(EmbeddingRequest).validate_python(
            {"model": "m", "input": turns}
        )
        assert isinstance(req_input, EmbeddingChatInputRequest)
        assert len(req_input.messages) == 10

    def test_batch_chat_rejects_like_plain_union(self, monkeypatch):
        monkeypatch.setenv("VLLM_MAX_COMPLETION_PROMPTS", "5")
        _clear_envs_cache()
        body = {"model": "m", "messages": [[{"role": "user", "content": "a"}]] * 6}
        plain_union = TypeAdapter(get_args(EmbeddingRequest)[0])

        with pytest.raises(VLLMValidationError) as expected:
            plain_union.validate_python(body)
        with pytest.raises(VLLMValidationError) as actual:
            TypeAdapter(EmbeddingRequest).validate_python(body)

        assert str(actual.value) == str(expected.value)
        assert actual.value.parameter == expected.value.parameter == "messages"

    @pytest.mark.parametrize(
        ("field_name", "item"),
        [
            ("texts", "hello"),
            ("images", "data:image/png;base64,AAA"),
            ("inputs", {"content": [{"type": "text", "text": "hello"}]}),
        ],
    )
    def test_cohere_embed_lists_rejected(self, monkeypatch, field_name, item):
        monkeypatch.setenv("VLLM_MAX_COMPLETION_PROMPTS", "5")
        _clear_envs_cache()

        with pytest.raises(
            VLLMValidationError, match=f"{field_name} list length"
        ) as exc_info:
            CohereEmbedRequest(**{"model": "m", field_name: [item] * 10})
        assert exc_info.value.parameter == field_name
        err_resp = create_error_response(exc_info.value)
        assert err_resp.error.code == 400
        assert err_resp.error.param == field_name

    @pytest.mark.parametrize(
        ("field_name", "item"),
        [
            ("texts", "hello"),
            ("images", "data:image/png;base64,AAA"),
            ("inputs", {"content": [{"type": "text", "text": "hello"}]}),
        ],
    )
    def test_cohere_embed_lists_within_limit_accepted(
        self, monkeypatch, field_name, item
    ):
        monkeypatch.setenv("VLLM_MAX_COMPLETION_PROMPTS", "5")
        _clear_envs_cache()

        req = CohereEmbedRequest(**{"model": "m", field_name: [item] * 5})
        assert len(getattr(req, field_name)) == 5
