# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

# pylint: skip-file

import logging
from unittest.mock import MagicMock, patch

import pytest
import requests
from datasets import Dataset

from paname.signal_extraction.model_wrappers.base import TextSamplingParameters
from paname.signal_extraction.model_wrappers.online_api_lm import (
    UNRECOVERABLE_TOKEN_ID,
    OpenAICompatibleLLMWrapper,
)


@pytest.fixture
def mock_openai_client():
    """
    Sets up a mock OpenAI client matching the Completions API structure
    used by OpenAICompatibleLLMWrapper.
    """
    with patch("paname.signal_extraction.model_wrappers.online_api_lm.OpenAI") as MockOpenAI:
        mock_instance = MagicMock()
        mock_instance.models.list.return_value.data = [
            MagicMock(id="Qwen/Qwen2.5-VL-7B-Instruct"),
            MagicMock(id="LucasMagnana/gpt2-perplexity_mia"),
        ]

        def mock_create(model="", prompt="", echo=False, logprobs=None, max_tokens=0):
            prompts = prompt if isinstance(prompt, list) else [prompt]

            choices = []
            for p in prompts:
                mock_logprobs = MagicMock()

                if max_tokens == 0 and echo:
                    num_input_tokens = len(p.split())  # simplified token count
                    n_top = logprobs if isinstance(logprobs, int) and logprobs > 0 else 1
                    mock_logprobs.token_logprobs = [None] + [-0.5] * (num_input_tokens)  # +1 for first token
                    mock_logprobs.top_logprobs = [
                        None  # first token has no context
                    ] + [
                        # As parsed at runtime by the openai client: a {token: logprob} dict per position.
                        {f"tok{a}-{j}": -0.5 - 0.1 * j for j in range(n_top)}
                        for a in range(num_input_tokens)
                    ]
                else:
                    mock_logprobs.token_logprobs = [-0.1] * max_tokens if max_tokens > 0 else []
                    mock_logprobs.top_logprobs = []

                mock_choice = MagicMock()
                mock_choice.logprobs = mock_logprobs
                mock_choice.text = p if echo else "mocked completion"
                mock_choice.finish_reason = "stop" if max_tokens > 0 else None

                choices.append(mock_choice)

            mock_response = MagicMock()
            mock_response.choices = choices

            return mock_response

        mock_instance.completions.create.side_effect = mock_create

        MockOpenAI.return_value = mock_instance

        yield MockOpenAI, mock_instance


@pytest.fixture(name="transformers_dataset")
def fixture_transformers_dataset():
    # Text Dataset
    user_text = ["I am a test sentence."]
    return Dataset.from_dict({"text": user_text})


class TestPseudoTokenize:
    """Unit tests for _pseudo_tokenize static method."""

    def test_basic_tokenization(self):
        prompt = "Hello world"
        char_token_heur = 5
        result = OpenAICompatibleLLMWrapper._pseudo_tokenize(prompt, char_token_heur)

        assert result == ["Hello", " worl", "d"]
        assert len(result) == 3

    def test_empty_string(self):
        prompt = ""
        char_token_heur = 5
        result = OpenAICompatibleLLMWrapper._pseudo_tokenize(prompt, char_token_heur)

        assert result == []
        assert len(result) == 0

    def test_single_character_heuristic(self):
        prompt = "abc"
        char_token_heur = 1
        result = OpenAICompatibleLLMWrapper._pseudo_tokenize(prompt, char_token_heur)

        assert result == ["a", "b", "c"]
        assert len(result) == 3

    def test_heuristic_larger_than_prompt(self):
        prompt = "Hi"
        char_token_heur = 10
        result = OpenAICompatibleLLMWrapper._pseudo_tokenize(prompt, char_token_heur)

        assert result == ["Hi"]
        assert len(result) == 1

    def test_unicode_characters(self):
        prompt = "你好世界"
        char_token_heur = 2
        result = OpenAICompatibleLLMWrapper._pseudo_tokenize(prompt, char_token_heur)

        assert result == ["你好", "世界"]
        assert len(result) == 2

    def test_whitespace_preservation(self):
        prompt = "  hello  "
        char_token_heur = 3
        result = OpenAICompatibleLLMWrapper._pseudo_tokenize(prompt, char_token_heur)

        assert result == ["  h", "ell", "o  "]

    def test_newline_characters(self):
        prompt = "line1\nline2"
        char_token_heur = 5
        result = OpenAICompatibleLLMWrapper._pseudo_tokenize(prompt, char_token_heur)

        assert result == ["line1", "\nline", "2"]

    def test_zero_heuristic_raises_error(self):
        prompt = "test"
        with pytest.raises(ValueError):
            OpenAICompatibleLLMWrapper._pseudo_tokenize(prompt, 0)

    def test_negative_heuristic(self):
        prompt = "test"
        with pytest.raises(ValueError):
            OpenAICompatibleLLMWrapper._pseudo_tokenize(prompt, -1)


class TestInitLogic:
    """Tests for __init__ method logic using mock_openai_client fixture"""

    def test_port_appended(self, mock_openai_client, caplog):

        wrapper = OpenAICompatibleLLMWrapper(
            model="Qwen/Qwen2.5-VL-7B-Instruct", backend="vllm", url="http://localhost", port=8099
        )

        assert wrapper.base_url == "http://localhost:8099"

    def test_no_port_appended(self, mock_openai_client):
        wrapper = OpenAICompatibleLLMWrapper(
            model="Qwen/Qwen2.5-VL-7B-Instruct", backend="vllm", url="http://localhost"
        )

        assert wrapper.base_url == "http://localhost"

    def test_already_port_in_url(self, mock_openai_client, caplog):
        with caplog.at_level(logging.WARNING):
            wrapper = OpenAICompatibleLLMWrapper(
                model="Qwen/Qwen2.5-VL-7B-Instruct", backend="vllm", url="http://localhost:8099", port=8999
            )
        assert "already contains a port" in caplog.text
        assert wrapper.base_url == "http://localhost:8099"

    def test_openai_got_called_well(self, mock_openai_client):
        MockOpenAI, _ = mock_openai_client
        _ = OpenAICompatibleLLMWrapper(
            model="Qwen/Qwen2.5-VL-7B-Instruct", backend="vllm", url="http://localhost", api_key="salisalu", port=8099
        )
        call_kwargs = MockOpenAI.call_args
        assert call_kwargs.kwargs.get("base_url") == "http://localhost:8099/v1"
        assert call_kwargs.kwargs.get("api_key") == "salisalu"

        _ = OpenAICompatibleLLMWrapper(
            model="Qwen/Qwen2.5-VL-7B-Instruct", backend="vllm", url="http://localhost", api_key=None, port=None
        )
        call_kwargs = MockOpenAI.call_args
        assert call_kwargs.kwargs.get("base_url") == "http://localhost/v1"
        assert call_kwargs.kwargs.get("api_key") == ""

    def test_model_list_errors(self, mock_openai_client):
        # model not in api
        with pytest.raises(ValueError, match="not available on API"):
            OpenAICompatibleLLMWrapper(model="missing-model", backend="vllm", url="http://localhost")

        # empty model list
        mock_openai_client[1].models.list.return_value.data = []

        with pytest.raises(ValueError, match="no models"):
            OpenAICompatibleLLMWrapper(model="Qwen/Qwen2.5-VL-7B-Instruct", backend="vllm", url="http://localhost")

        # when models.list() fails
        mock_openai_client[1].models.list.side_effect = Exception("Connection refused")

        with pytest.raises(ConnectionError, match="Connection failed"):
            OpenAICompatibleLLMWrapper(model="Qwen/Qwen2.5-VL-7B-Instruct", backend="vllm", url="http://localhost")

    def test_backend_logs_warning(self, mock_openai_client, caplog):
        with caplog.at_level(logging.WARNING):
            OpenAICompatibleLLMWrapper(model="Qwen/Qwen2.5-VL-7B-Instruct", backend="llama.cpp", url="http://localhost")

        assert "doesn't implement full compatibility" in caplog.text
        assert any(record.levelno == logging.WARNING for record in caplog.records)
        caplog.clear()

        with caplog.at_level(logging.WARNING):
            OpenAICompatibleLLMWrapper(
                model="Qwen/Qwen2.5-VL-7B-Instruct", backend="custom-backend", url="http://localhost"
            )

        assert "hasn't been tested" in caplog.text
        assert any(record.levelno == logging.WARNING for record in caplog.records)
        caplog.clear()

        with caplog.at_level(logging.WARNING):
            OpenAICompatibleLLMWrapper(model="Qwen/Qwen2.5-VL-7B-Instruct", backend="vllm", url="http://localhost")

        backend_warnings = [
            r for r in caplog.records if "hasn't been tested" in r.message or "doesn't implement" in r.message
        ]
        assert len(backend_warnings) == 0

    def test_model_max_length_logs_warning(self, mock_openai_client, caplog):

        # max token so  no error
        with caplog.at_level(logging.WARNING):
            OpenAICompatibleLLMWrapper(
                model="Qwen/Qwen2.5-VL-7B-Instruct",
                backend="vllm",
                url="http://localhost",
                model_max_length=4096,
                handling_long_prompts="no_handling",
            )

        length_warnings = [r for r in caplog.records if "No token max len given" in r.message]
        assert len(length_warnings) == 0

        caplog.clear()

        # no max len so error and fallback to no handling
        with caplog.at_level(logging.WARNING):
            wrapper = OpenAICompatibleLLMWrapper(
                model="Qwen/Qwen2.5-VL-7B-Instruct",
                backend="vllm",
                url="http://localhost",
                model_max_length=None,
                handling_long_prompts="truncation_w_heuristic",
            )

        assert "No token max len given" in caplog.text
        assert any(record.levelno == logging.WARNING for record in caplog.records)
        assert wrapper.handling_long_prompts == "no_handling"
        caplog.clear()

    def test_handling_long_prompts(self, mock_openai_client, caplog):

        # max len and tokenizer so all good
        with patch("paname.signal_extraction.model_wrappers.online_api_lm.requests.post") as mock_post:
            mock_response = MagicMock()
            mock_response.status_code = 200
            mock_post.return_value = mock_response

            wrapper = OpenAICompatibleLLMWrapper(
                model="Qwen/Qwen2.5-VL-7B-Instruct",
                backend="vllm",
                url="http://localhost",
                model_max_length=1024,
                handling_long_prompts="truncation_w_tokenizer",
            )

        assert wrapper.handling_long_prompts == "truncation_w_tokenizer"

        # max and tokenizer but error API format connecting so fallback
        with (
            patch("paname.signal_extraction.model_wrappers.online_api_lm.requests") as mock_requests,
            caplog.at_level(logging.WARNING),
        ):
            mock_response = MagicMock()
            mock_response.status_code = 404
            mock_requests.post.return_value = mock_response

            wrapper = OpenAICompatibleLLMWrapper(
                model="Qwen/Qwen2.5-VL-7B-Instruct",
                backend="vllm",
                url="http://localhost",
                model_max_length=1024,
                handling_long_prompts="truncation_w_tokenizer",
            )

        assert wrapper.handling_long_prompts == "truncation_w_heuristic"
        assert "fallback to heuristic" in caplog.text
        caplog.clear()

        # max and tokenizer but error connecting API format connecting so fallback
        with (
            patch("paname.signal_extraction.model_wrappers.online_api_lm.requests.post") as mock_post,
            caplog.at_level(logging.WARNING),
        ):
            mock_post.side_effect = requests.exceptions.RequestException("Connection refused")

            wrapper = OpenAICompatibleLLMWrapper(
                model="Qwen/Qwen2.5-VL-7B-Instruct",
                backend="vllm",
                url="http://localhost",
                handling_long_prompts="truncation_w_tokenizer",
                model_max_length=1024,
            )

        assert wrapper.handling_long_prompts == "truncation_w_heuristic"
        assert wrapper.pseudo_token_size == 3
        assert "fallback to heuristic" in caplog.text
        caplog.clear()

        # max token and truncation w heuristic to heuristic
        wrapper = OpenAICompatibleLLMWrapper(
            model="Qwen/Qwen2.5-VL-7B-Instruct",
            backend="vllm",
            url="http://localhost",
            handling_long_prompts="truncation_w_heuristic",
            model_max_length=1024,
        )

        assert wrapper.handling_long_prompts == "truncation_w_heuristic"
        assert wrapper.pseudo_token_size == 3

        # max token and truncation w heuristic to heuristic
        wrapper = OpenAICompatibleLLMWrapper(
            model="Qwen/Qwen2.5-VL-7B-Instruct",
            backend="vllm",
            url="http://localhost",
            handling_long_prompts="truncation_w_heuristic",
            model_max_length=1024,
            pseudo_token_size=10,
        )

        assert wrapper.handling_long_prompts == "truncation_w_heuristic"
        assert wrapper.pseudo_token_size == 10

        with pytest.raises(ValueError, match="Handling long prompts"):
            wrapper = OpenAICompatibleLLMWrapper(
                model="Qwen/Qwen2.5-VL-7B-Instruct",
                backend="vllm",
                url="http://localhost",
                handling_long_prompts="sliding",  # type: ignore
                model_max_length=1024,
            )

    def test_successful_initialization_w_maxlen(self, mock_openai_client):
        with patch("paname.signal_extraction.model_wrappers.online_api_lm.requests.post") as mock_post:
            mock_response = MagicMock()
            mock_response.status_code = 200
            mock_post.return_value = mock_response

            wrapper = OpenAICompatibleLLMWrapper(
                model="Qwen/Qwen2.5-VL-7B-Instruct", backend="vllm", url="http://localhost", model_max_length=1024
            )

            assert wrapper.model == "Qwen/Qwen2.5-VL-7B-Instruct"
            assert wrapper.backend == "vllm"
            assert wrapper.base_url == "http://localhost"
            assert wrapper.handling_long_prompts == "truncation_w_tokenizer"


class TestQueryAPI:
    @pytest.mark.parametrize("top_k", [2, 21])
    def test_get_causal_logprobs_topk(self, mock_openai_client, caplog, top_k):
        """Top-k parsing: rank-ordered, and token strings mapped to ids via /tokenize."""
        wrapper = OpenAICompatibleLLMWrapper(
            model="Qwen/Qwen2.5-VL-7B-Instruct",
            backend="vllm",
            url="http://localhost",
            handling_long_prompts="no_handling",
        )
        wrapper._tokenize_api_available = True
        token_to_id: dict[str, int] = {}

        def fake_post(url: str, json: dict[str, object] | None = None, timeout: float | None = None) -> MagicMock:
            token = str(json["prompt"]) if json is not None else ""
            token_to_id.setdefault(token, len(token_to_id) + 1)
            resp = MagicMock()
            resp.status_code = 200
            resp.json.return_value = {"tokens": [token_to_id[token]]}
            return resp

        with patch.object(wrapper._req_session, "post", side_effect=fake_post):
            parameters = TextSamplingParameters(top_k=top_k)
            result = wrapper.get_causal_logprobs_topk({"text": ["sali salu"]}, parameters)

        token_ids, logprobs = result[0]
        # Mock: "sali salu" has 2 logprob-carrying positions (the first token has no context)
        effective_top_k = min(top_k, 20)
        assert parameters.top_k == top_k
        assert token_ids.shape == (2, effective_top_k)
        assert logprobs.shape == (2, effective_top_k)
        _, client = mock_openai_client
        assert client.completions.create.call_args.kwargs["logprobs"] == effective_top_k
        if top_k > 20:
            assert "top_k has been set to 20 (OpenAI API limit), got 21" in caplog.text
        assert token_ids[0, :2].tolist() == [token_to_id["tok0-0"], token_to_id["tok0-1"]]
        assert token_ids[1, :2].tolist() == [token_to_id["tok1-0"], token_to_id["tok1-1"]]
        assert logprobs[0, :2].tolist() == pytest.approx([-0.5, -0.6])
        assert logprobs[1, :2].tolist() == pytest.approx([-0.5, -0.6])

    def test_get_causal_logprobs_topk_unrecoverable_token_maps_to_sentinel(self, mock_openai_client):
        """Unrecoverable top-k slots map to the sentinel id -1: a non-round-trippable token
        string (logprob kept) and a position collapsed by identical decoded strings (-inf)."""
        MockOpenAI, mock_instance = mock_openai_client
        wrapper = OpenAICompatibleLLMWrapper(
            model="Qwen/Qwen2.5-VL-7B-Instruct",
            backend="vllm",
            url="http://localhost",
            handling_long_prompts="no_handling",
        )
        wrapper._tokenize_api_available = True

        def fake_create(model="", prompt="", echo=False, logprobs=None, max_tokens=0):
            mock_logprobs = MagicMock()
            mock_logprobs.token_logprobs = [None, -0.5, -0.5]
            mock_logprobs.top_logprobs = [
                None,
                {"": -0.5, "tokA": -0.6},  # "" decodes to the empty string: not round-trippable
                {"tokB": -0.5},  # one string collapsed: the missing slot gets the sentinel
            ]
            mock_choice = MagicMock()
            mock_choice.logprobs = mock_logprobs
            mock_choice.text = ""
            mock_choice.finish_reason = None
            mock_response = MagicMock()
            mock_response.choices = [mock_choice]
            return mock_response

        token_to_id: dict[str, int] = {}

        def fake_post(url: str, json: dict[str, object] | None = None, timeout: float | None = None) -> MagicMock:
            token = str(json["prompt"]) if json is not None else ""
            if token == "":
                resp = MagicMock()
                resp.status_code = 200
                resp.json.return_value = {"tokens": []}
                return resp
            token_to_id.setdefault(token, len(token_to_id) + 1)
            resp = MagicMock()
            resp.status_code = 200
            resp.json.return_value = {"tokens": [token_to_id[token]]}
            return resp

        mock_instance.completions.create = MagicMock(side_effect=fake_create)
        with patch.object(wrapper._req_session, "post", side_effect=fake_post):
            result = wrapper.get_causal_logprobs_topk({"text": ["sali salu"]}, TextSamplingParameters(top_k=2))

        token_ids, logprobs = result[0]
        assert token_ids.shape == (2, 2)
        # The empty string maps to the sentinel; its logprob is kept in place.
        assert token_ids[0].tolist() == [UNRECOVERABLE_TOKEN_ID, token_to_id["tokA"]]
        assert logprobs[0].tolist() == pytest.approx([-0.5, -0.6])
        # The collapsed position keeps its recoverable entry, then the sentinel slot with -inf.
        assert token_ids[1].tolist() == [token_to_id["tokB"], UNRECOVERABLE_TOKEN_ID]
        assert logprobs[1].tolist() == pytest.approx([-0.5, float("-inf")])

    def test_get_causal_logprobs_topk_validation(self, mock_openai_client):
        wrapper = OpenAICompatibleLLMWrapper(
            model="Qwen/Qwen2.5-VL-7B-Instruct",
            backend="vllm",
            url="http://localhost",
            handling_long_prompts="no_handling",
        )
        wrapper._tokenize_api_available = True
        with pytest.raises(ValueError):
            wrapper.get_causal_logprobs_topk({"text": ["sali salu"]}, TextSamplingParameters(top_k=0))

    def test_get_causal_logprobs_topk_requires_tokenize_api(self, mock_openai_client):
        wrapper = OpenAICompatibleLLMWrapper(
            model="Qwen/Qwen2.5-VL-7B-Instruct",
            backend="vllm",
            url="http://localhost",
            handling_long_prompts="no_handling",
        )
        wrapper._tokenize_api_available = False
        with pytest.raises(NotImplementedError):
            wrapper.get_causal_logprobs_topk({"text": ["sali salu"]}, TextSamplingParameters(top_k=2))

    def test_query_logprobs(self, mock_openai_client):
        wrapper = OpenAICompatibleLLMWrapper(
            model="Qwen/Qwen2.5-VL-7B-Instruct", backend="vllm", url="http://localhost", api_key=None, port=8999
        )
        assert wrapper._query_logprobs_inputs(["sali salu", "okidoki"]) == [[-0.5, -0.5], [-0.5]]
        assert len(wrapper._query_logprobs_inputs(["sali salu", "okidoki"] * 10)) == 20

    def test_preprocess(self, mock_openai_client, transformers_dataset):
        wrapper = OpenAICompatibleLLMWrapper(
            model="Qwen/Qwen2.5-VL-7B-Instruct",
            backend="vllm",
            url="http://localhost",
            model_max_length=1024,
            handling_long_prompts="no_handling",
        )
        assert wrapper._preprocess_batch(transformers_dataset) == ["I am a test sentence."]

        wrapper = OpenAICompatibleLLMWrapper(
            model="Qwen/Qwen2.5-VL-7B-Instruct",
            backend="vllm",
            url="http://localhost",
            model_max_length=1024,
            handling_long_prompts="truncation_w_heuristic",
        )
        wrapper._pseudo_tokenize = MagicMock(return_value=["I a", "m a", " te", "st ", "sen", "ten", "ce ", "."])
        assert wrapper._preprocess_batch(transformers_dataset) == ["I am a test sentence."]
        wrapper.model_max_length = 3
        assert wrapper._preprocess_batch(transformers_dataset) == ["I am a"]

        with patch("paname.signal_extraction.model_wrappers.online_api_lm.requests.post") as mock_post:
            mock_response = MagicMock()
            mock_response.status_code = 200
            mock_post.return_value = mock_response

            wrapper = OpenAICompatibleLLMWrapper(
                model="Qwen/Qwen2.5-VL-7B-Instruct",
                backend="vllm",
                url="http://localhost",
                model_max_length=1024,
                handling_long_prompts="truncation_w_tokenizer",
            )

        wrapper._tokenize_w_api = MagicMock(return_value=[1, 2, 5, 6, 7])
        assert wrapper._preprocess_batch(transformers_dataset) == ["I am a test sentence."]
        wrapper.model_max_length = 3
        wrapper._tokenize_w_api = MagicMock(return_value=[1, 2, 5, 6, 7])
        wrapper._detokenize_w_api = MagicMock(side_effect=lambda tokens: "x" * len(tokens))
        assert wrapper._preprocess_batch(transformers_dataset) == ["xx"]  # testing joining the right number of tokens
