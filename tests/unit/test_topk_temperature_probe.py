import logging
import math   # new: used by _logprobs_from_logits
import os     # new: reads LLM_TEST_URL / LLM_TEST_MODEL for the integration test
from unittest.mock import MagicMock, patch

import pytest
import requests
from datasets import Dataset

from paname.signal_extraction.model_wrappers.online_api_lm import OpenAICompatibleLLMWrapper


