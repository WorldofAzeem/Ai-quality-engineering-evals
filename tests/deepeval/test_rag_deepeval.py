from __future__ import annotations

import json
import os
import re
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
REQUEST_TIMEOUT = int(os.getenv("EVAL_TIMEOUT_SECONDS", "180"))
RUN_ASYNC = os.getenv("DEEPEVAL_RUN_ASYNC", "false").strip().lower() in {"1", "true", "yes"}
INCLUDE_REASON = os.getenv("DEEPEVAL_INCLUDE_REASON", "true").strip().lower() in {"1", "true", "yes"}
OLLAMA_KEEP_ALIVE = os.getenv("OLLAMA_KEEP_ALIVE", "15m")

GOLDEN_PATH = Path(__file__).resolve().parent / "golden_qa.json"

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE | re.MULTILINE)


def _extract_json_object(raw: str) -> str:
    cleaned = _FENCE_RE.sub("", raw).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


class OllamaJudgeLLM(DeepEvalBaseLLM):
    def __init__(self, model_name: str = JUDGE_MODEL, base_url: str = OLLAMA_BASE_URL) -> None:
        self.model_name = model_name
        self.base_url = base_url.rstrip("/")
        super().__init__(model_name=model_name)

    def load_model(self) -> str:
        return self.model_name

    def get_model_name(self) -> str:
        return f"ollama/{self.model_name}"

    def _chat(self, messages: list[dict[str, str]], schema: Any | None = None) -> str:
        payload: dict[str, Any] = {
            "model": self.model_name,
            "stream": False,
            "keep_alive": OLLAMA_KEEP_ALIVE,
            "messages": messages,
            "options": {
                "temperature": 0,
                "num_ctx": int(os.getenv("OLLAMA_JUDGE_CTX", "4096")),
            },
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

    def _validate_schema(self, content: str, schema: Any) -> Any:
        candidate = _extract_json_object(content)
        parsed = json.loads(candidate)
        if hasattr(schema, "model_validate"):
            return schema.model_validate(parsed)
        return parsed

    def generate(self, prompt: str, schema: Any | None = None) -> Any:
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a strict evaluation judge. Follow instructions literally and "
                    "never invent facts outside the provided prompt."
                ),
            },
            {"role": "user", "content": prompt},
        ]
        content = self._chat(messages, schema=schema)
        if schema is None:
            return content

        try:
            return self._validate_schema(content, schema)
        except Exception as first_err:
            repair_messages = messages + [
                {"role": "assistant", "content": content[:2000]},
                {
                    "role": "user",
                    "content": (
                        "Your previous response did not match the required JSON schema. "
                        "Return ONLY valid JSON matching the schema with no extra text."
                    ),
                },
            ]
            repaired = self._chat(repair_messages, schema=schema)
            try:
                return self._validate_schema(repaired, schema)
            except Exception as second_err:
                snippet = repaired[:300].replace("\n", " ")
                raise ValueError(
                    f"OllamaJudgeLLM schema validation failed after repair "
                    f"(first={first_err}; second={second_err}; raw={snippet!r})"
                ) from second_err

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
        FaithfulnessMetric(threshold=0.5, model=judge_llm, include_reason=INCLUDE_REASON),
        AnswerRelevancyMetric(threshold=0.5, model=judge_llm, include_reason=INCLUDE_REASON),
    ]
    assert_test(test_case, metrics, run_async=RUN_ASYNC)