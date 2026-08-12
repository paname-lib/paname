# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

# pylint: skip-file

import logging
from unittest.mock import MagicMock, patch

import pytest
import requests
from datasets import Dataset

from paname.signal_extraction.model_wrappers.online_api_lm import OpenAICompatibleLLMWrapper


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
                    mock_logprobs.token_logprobs = [None] + [-0.5] * (num_input_tokens)  # +1 for first token
                else:
                    mock_logprobs.token_logprobs = [-0.1] * max_tokens if max_tokens > 0 else []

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

    def test_backend_logs_error(self, mock_openai_client, caplog):
        with caplog.at_level(logging.ERROR):
            OpenAICompatibleLLMWrapper(model="Qwen/Qwen2.5-VL-7B-Instruct", backend="llama.cpp", url="http://localhost")

        assert "doesn't implement full compatibility" in caplog.text
        assert any(record.levelno == logging.ERROR for record in caplog.records)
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
                model="Qwen/Qwen2.5-VL-7B-Instruct", backend="vllm", url="http://localhost", model_max_length=4096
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
        with patch("paname.signal_extraction.model_wrappers.online_api_lm.requests") as mock_requests:
            with caplog.at_level(logging.WARNING):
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
        with patch("paname.signal_extraction.model_wrappers.online_api_lm.requests.post") as mock_post:
            with caplog.at_level(logging.WARNING):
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
    def test_tokenize_and_detokenize(self, mock_openai_client):
        wrapper = OpenAICompatibleLLMWrapper(
            model="Qwen/Qwen2.5-VL-7B-Instruct", backend="vllm", url="http://localhost"
        )
        tokenize_response = MagicMock()
        tokenize_response.json.return_value = {"tokens": [1, 2, 3]}
        detokenize_response = MagicMock()
        detokenize_response.json.return_value = {"prompt": "ABC"}
        wrapper._req_session = MagicMock()
        wrapper._req_session.post.side_effect = [tokenize_response, detokenize_response]

        assert wrapper.tokenize("ABC", add_special_tokens=False) == [1, 2, 3]
        assert wrapper.detokenize([1, 2, 3]) == "ABC"
        assert wrapper._req_session.post.call_args_list == [
            (
                ("http://localhost/tokenize",),
                {"json": {"model": wrapper.model, "prompt": "ABC", "add_special_tokens": False}, "timeout": 5},
            ),
            (("http://localhost/detokenize",), {"json": {"model": wrapper.model, "tokens": [1, 2, 3]}, "timeout": 5}),
        ]

    def test_get_prompt_logprobs(self, mock_openai_client):
        wrapper = OpenAICompatibleLLMWrapper(
            model="Qwen/Qwen2.5-VL-7B-Instruct", backend="vllm", url="http://localhost"
        )
        prompt_logprobs = MagicMock()
        wrapper.client.completions.create.side_effect = None
        wrapper.client.completions.create.return_value.choices = [MagicMock(logprobs=prompt_logprobs)]

        assert wrapper.get_prompt_logprobs([1, 2, 3], requested_top_logprobs=2) is prompt_logprobs
        wrapper.client.completions.create.assert_called_once_with(
            model=wrapper.model,
            prompt=[1, 2, 3],
            logprobs=2,
            max_tokens=0,
            echo=True,
        )

    def test_not_implemented_all_logprobs(self, mock_openai_client):
        wrapper = OpenAICompatibleLLMWrapper(
            model="Qwen/Qwen2.5-VL-7B-Instruct", backend="vllm", url="http://localhost", api_key=None, port=8999
        )
        with pytest.raises(NotImplementedError):
            wrapper.get_all_causal_logprobs({"text": ["paname", "membership inference"]})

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

        wrapper.tokenize = MagicMock(return_value=[1, 2, 5, 6, 7])
        assert wrapper._preprocess_batch(transformers_dataset) == ["I am a test sentence."]
        wrapper.model_max_length = 3
        wrapper.tokenize = MagicMock(return_value=[1, 2, 5, 6, 7])
        wrapper.detokenize = MagicMock(side_effect=lambda tokens: "x" * len(tokens))
        assert wrapper._preprocess_batch(transformers_dataset) == ["xx"]  # testing joining the right number of tokens
