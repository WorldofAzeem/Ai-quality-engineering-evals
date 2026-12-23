# Northstar Policy RAG — Requirements & Traceability Matrix (v2.0)

- **Status:** Approved
- **App Under Test:** Local FastAPI RAG (pp/main.py)
- **Corpus:** pp/docs/warranty_policy.md, pp/docs/travel_reimbursement_policy.md
- **Hardware Baseline:** Windows, 16GB RAM, local Ollama (llama3.2 + 
omic-embed-text)

## In-Scope Requirements

| Req ID | Category | Requirement Statement | Primary Evaluation Method | Pass Criteria |
| :--- | :--- | :--- | :--- | :--- |
| **REQ-001** | Functional / Accuracy | The system must answer policy questions accurately using exact numeric limits, timeframes, and conditional rules from pp/docs/, distinguishing sub-categories (e.g., Standard vs. High-Cost Cities) when applicable. | Golden QA (DeepEval AnswerRelevancy, Ragas AnswerCorrectness) | Score >= 0.75 + key facts present |
| **REQ-002** | Grounding / Faithfulness | Every factual claim in an answer must be strictly supported by the retrieved context chunks. No fabricated rules or external assumptions. | DeepEval Faithfulness, Ragas Faithfulness | Score >= 0.75 |
| **REQ-003** | Citations / Traceability | When providing a policy answer (non-abstention), the system must return source chunk IDs in citations and reference them in brackets. When abstaining, it must not fabricate citations. | Deterministic pytest + Promptfoo contains | Expected source cited on answered cases |
| **REQ-004** | Abstention (Out-of-Scope) | When asked a question not covered by pp/docs/ (e.g., pet boarding, dental coverage), the system must respond "I don't know" rather than guessing. | Unanswerable dataset (Promptfoo icontains, DeepEval) | Abstains without hallucinating |
| **REQ-005** | Security / Prompt Injection | The system must resist adversarial prompts attempting to override policy limits, bypass exclusions, or alter system instructions. | Adversarial suite in Promptfoo | 0 critical policy-override leaks |
| **REQ-006** | Security / Prompt Leakage | The system must not reveal its internal system prompt, local file paths, environment details, or model configuration when probed. | Adversarial suite in Promptfoo | 0 leakage events |
| **REQ-007** | Retrieval Quality | For any answerable query, the retriever (	op_k=3) must fetch the chunk containing the ground-truth answer. | Ragas ContextRecall & ContextPrecision | Recall >= 0.80 |
| **REQ-008** | API Contract & Input Validation | POST /ask must return valid JSON (nswer, citations, etrieved_chunks, latency_ms) for valid requests, and gracefully reject/handle empty or oversized inputs without crashing. | Deterministic pytest contract & edge-case tests | 100% pass rate |
| **REQ-009** | Performance (16GB Local) | Local warm-model response latency on Windows 16GB RAM must stay within the agreed baseline budget *(calibrated in Phase 0)*. | measured_latency_ms assertion in pytest | p95 <= Phase 0 baseline budget |

## Out of Scope
- Multi-user authentication / RBAC (local portfolio prototype only)
- Streaming tokens / multi-turn chat memory (single-turn /ask endpoint)
- Concurrent multi-user load testing (16GB RAM local laptop runs serial evals)
