# SPDX-FileCopyrightText: 2025 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
#
# SPDX-License-Identifier: LicenseRef-PanameLicense

# pylint: skip-file

import logging
import math
import os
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

        wrapper._tokenize_w_api = MagicMock(return_value=[1, 2, 5, 6, 7])
        assert wrapper._preprocess_batch(transformers_dataset) == ["I am a test sentence."]
        wrapper.model_max_length = 3
        wrapper._tokenize_w_api = MagicMock(return_value=[1, 2, 5, 6, 7])
        wrapper._detokenize_w_api = MagicMock(side_effect=lambda tokens: "x" * len(tokens))
        assert wrapper._preprocess_batch(transformers_dataset) == ["xx"]  # testing joining the right number of tokens


BASE_LOGITS = {" the": 2.0, " a": 1.0, " an": 0.5, " this": 0.0, " that": -0.5, " one": -1.0}


def _logprobs_from_logits(logits: dict[str, float], temperature: float) -> dict[str, float]:
    """Log-softmax of logits / temperature (what a 'processed_logprobs' backend would return)."""
    scaled = {tok: v / temperature for tok, v in logits.items()}
    log_z = math.log(sum(math.exp(v) for v in scaled.values()))
    return {tok: v - log_z for tok, v in scaled.items()}


def _make_create(processed: bool, extra_sampled_token: bool = False):
    """Fake completions.create returning top_logprobs, optionally scaled by temperature."""

    def create(model="", prompt="", logprobs=None, max_tokens=0, temperature=1.0, **_):
        # 'raw' backends ignore temperature when reporting logprobs
        step = _logprobs_from_logits(BASE_LOGITS, temperature if processed else 1.0)
        top = dict(sorted(step.items(), key=lambda kv: kv[1], reverse=True)[:logprobs])
        if extra_sampled_token:  # vLLM adds the sampled token to the dict, even when it is outside the top-k
            top[" one"] = step[" one"]
        choice = MagicMock()
        choice.logprobs.top_logprobs = [top]
        response = MagicMock()
        response.choices = [choice]
        return response

    return create


@pytest.fixture(name="wrapper")
def fixture_wrapper(mock_openai_client):
    return OpenAICompatibleLLMWrapper(model="Qwen/Qwen2.5-VL-7B-Instruct", backend="vllm", url="http://localhost")


class TestTemperatureProbe:
    def test_topk_is_sorted_and_trimmed(self, wrapper, mock_openai_client):
        mock_openai_client[1].completions.create.side_effect = _make_create(processed=False, extra_sampled_token=True)
        result = wrapper.get_topk_next_token_logprobs("The cat sat on", top_k=3)

        assert list(result) == [" the", " a", " an"]  # sampled " one" dropped, ordered by likelihood
        assert all(v <= 0 for v in result.values())

    def test_topk_sends_expected_params(self, wrapper, mock_openai_client):
        mock_openai_client[1].completions.create.side_effect = _make_create(processed=False)
        wrapper.get_topk_next_token_logprobs("hello", top_k=4, temperature=0.7)

        kwargs = mock_openai_client[1].completions.create.call_args.kwargs
        assert kwargs["max_tokens"] == 1
        assert kwargs["logprobs"] == 4
        assert kwargs["temperature"] == 0.7

    def test_topk_rejects_zero_temperature(self, wrapper):
        with pytest.raises(ValueError, match="temperature"):
            wrapper.get_topk_next_token_logprobs("hello", temperature=0)

    def test_pre_temperature_logprobs_detected(self, wrapper, mock_openai_client):
        mock_openai_client[1].completions.create.side_effect = _make_create(processed=False)
        report = wrapper.check_logprobs_temperature_invariance("The cat sat on")

        assert report["invariant"] is True
        assert report["max_abs_diff"] == pytest.approx(0.0, abs=1e-9)

    def test_post_temperature_logprobs_detected(self, wrapper, mock_openai_client):
        mock_openai_client[1].completions.create.side_effect = _make_create(processed=True)
        report = wrapper.check_logprobs_temperature_invariance("The cat sat on", temperatures=(1.0, 0.2))

        assert report["invariant"] is False
        assert report["max_abs_diff"] > 0.1
        by_temp = report["logprobs_by_temperature"]
        assert by_temp[0.2][" the"] > by_temp[1.0][" the"]  # T<1 sharpens: top-1 logprob closer to 0

    def test_needs_two_temperatures(self, wrapper):
        with pytest.raises(ValueError, match="at least two"):
            wrapper.check_logprobs_temperature_invariance("hello", temperatures=(1.0,))


# ----------------------------------------------------------------------
# Opt-in llm_api test against a real server (local vLLM or the team instance).
# Skipped unless LLM_TEST_URL and LLM_TEST_MODEL are set, so CI stays offline and green.
#
#   LLM_TEST_URL=http://localhost:8000 LLM_TEST_MODEL=Qwen/Qwen2.5-0.5B pytest -m llm_api -s
#   (optional) LLM_EXPECT_TEMPERATURE_INVARIANT=1  -> assert pre-temperature (vLLM default raw_logprobs)
#                                                  =0  -> assert post-temperature (processed_logprobs)
# ----------------------------------------------------------------------
@pytest.mark.llm_api
@pytest.mark.skipif(
    not (os.environ.get("LLM_TEST_URL") and os.environ.get("LLM_TEST_MODEL")),
    reason="set LLM_TEST_URL and LLM_TEST_MODEL to run against a real OpenAI-compatible server",
)
def test_real_server_logprobs_temperature():
    wrapper = OpenAICompatibleLLMWrapper(
        model=os.environ["LLM_TEST_MODEL"],
        backend="vllm",
        url=os.environ["LLM_TEST_URL"],
        api_key=os.environ.get("LLM_TEST_API_KEY"),  # TODO force the use of an API Key ?
        model_max_length=int(os.environ.get("LLM_TEST_MAX_LEN", "1024")),
    )
    # open-ended prompt => spread-out distribution, so temperature scaling would be clearly visible
    report = wrapper.check_logprobs_temperature_invariance("My favourite thing to do on a rainy day is", top_k=5)
    print(f"\ninvariant={report['invariant']} max_abs_diff={report['max_abs_diff']:.4f}")
    for t, lp in report["logprobs_by_temperature"].items():
        print(f"  T={t}: {lp}")

    expected = os.environ.get("LLM_EXPECT_TEMPERATURE_INVARIANT")
    if expected is not None:
        assert report["invariant"] is (expected == "1")
