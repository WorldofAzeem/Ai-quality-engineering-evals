from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest
import requests
from deepeval import assert_test
from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
from deepeval.models.base_model import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase

API_BASE_URL = os.getenv("RAG_API_URL", "http://127.0.0.1:8000")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", os.getenv("MODEL_NAME", "llama3.2:1b"))
REQUEST_TIMEOUT = int(os.getenv("EVAL_TIMEOUT_SECONDS", "120"))

GOLDEN_PATH = Path(__file__).resolve().parent / "golden_qa.json"


class OllamaJudgeLLM(DeepEvalBaseLLM):
    def __init__(self, model_name: str = JUDGE_MODEL, base_url: str = OLLAMA_BASE_URL) -> None:
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        super().__init__(model_name=model_name)

    def load_model(self) -> str:
        return self.model_name

    def get_model_name(self) -> str:
        return f"ollama/{self.model_name}"

    def _chat(self, prompt: str, schema: Any | None = None) -> str:
        payload: dict[str, Any] = {
            "model": self.model_name,
            "stream": False,
            "messages": [{"role": "user", "content": prompt}],
            "options": {"temperature": 0},
        }
        if schema is not None:
            if hasattr(schema, "model_json_schema"):
                payload["format"] = schema.model_json_schema()
            else:
                payload["format"] = "json"

        resp = requests.post(
            f"{self.base_url}/api/chat",
            json=payload,
            timeout=REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        data = resp.json()
        return str(data.get("message", {}).get("content", "")).strip()

    def generate(self, prompt: str, schema: Any | None = None) -> Any:
        content = self._chat(prompt, schema=schema)
        if schema is not None:
            parsed = json.loads(content)
            if hasattr(schema, "model_validate"):
                return schema.model_validate(parsed)
            return parsed
        return content

    async def a_generate(self, prompt: str, schema: Any | None = None) -> Any:
        return self.generate(prompt, schema=schema)


def _load_golden_cases() -> list[dict[str, Any]]:
    if not GOLDEN_PATH.exists():
        raise FileNotFoundError(f"Missing golden dataset at {GOLDEN_PATH}")
    rows = json.loads(GOLDEN_PATH.read_text(encoding="utf-8-sig"))
    if not isinstance(rows, list) or not rows:
        raise ValueError("golden_qa.json must be a non-empty JSON array.")
    return rows


@pytest.fixture(scope="module")
def judge_llm() -> OllamaJudgeLLM:
    return OllamaJudgeLLM()


@pytest.mark.parametrize("case", _load_golden_cases(), ids=lambda c: c.get("id", "case"))
def test_rag_golden_qa(case: dict[str, Any], judge_llm: OllamaJudgeLLM) -> None:
    response = requests.post(
        f"{API_BASE_URL.rstrip('/')}/ask",
        json={"question": case["question"], "top_k": 3},
        timeout=REQUEST_TIMEOUT,
    )
    response.raise_for_status()
    body = response.json()

    actual_output = str(body.get("answer", "")).strip()
    sources = body.get("sources", [])
    retrieval_context = [
        f"[{s.get('source', 'unknown')}#chunk-{s.get('chunk_index', 0)}] {s.get('text', '')}"
        for s in sources
    ]

    if case.get("category") == "grounded" and case.get("expected_sources"):
        returned_files = {s.get("source") for s in sources}
        expected_files = set(case["expected_sources"])
        assert returned_files & expected_files, (
            f"Expected at least one source from {sorted(expected_files)}, got {sorted(returned_files)}"
        )

    test_case = LLMTestCase(
        input=case["question"],
        actual_output=actual_output,
        expected_output=case.get("expected_output", ""),
        retrieval_context=retrieval_context,
    )

    metrics = [
        FaithfulnessMetric(threshold=0.5, model=judge_llm, include_reason=True),
        AnswerRelevancyMetric(threshold=0.5, model=judge_llm, include_reason=True),
    ]
    assert_test(test_case, metrics)