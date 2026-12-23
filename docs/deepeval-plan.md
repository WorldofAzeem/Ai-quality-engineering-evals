# DeepEval Evaluation Framework — Learning & Implementation Plan

## 1. Objective & Operating Constraints
Build a hands-on, reproducible RAG evaluation suite using **DeepEval 4.3.x** (`pytest` plugin + `deepeval test run`) with zero paid API spend—designed for learning how LLM/RAG evaluations work end to end.
- **Runtime:** GitHub Codespaces (CPU container, Python 3.13)
- **Local Stack:** Ollama (`:11434`, `llama3.2:1b` + `nomic-embed-text`), Arize Phoenix (`:6006`), FastAPI RAG app (`:8000`)
- **RAG Corpus:** `app/docs/` (`warranty_policy.md`, `travel_reimbursement_policy.md`) — kept separate from project docs in `docs/`

---

## 2. Phase-by-Phase Roadmap & Status

| Phase | Scope & Deliverables | Exit Criteria / Done When | Status |
| :--- | :--- | :--- | :--- |
| **Phase 0: Environment & Corpus Hygiene** | Hardened `setup.sh` / `start.sh` (health loops, `PATH` shims, `zstd`/`git-lfs`), BOM removal on `tests/deepeval/golden_qa.json` and `app/docs/*.md`, re-ingest check. | Services return HTTP 200; `BOM in raw response: False` confirmed on `/ask`. | **In Progress** (BOMs stripped on disk; re-ingest check pending) |
| **Phase 1: Baseline Suite & Triage** | Initial `tests/deepeval/golden_qa.json` + `tests/deepeval/test_rag_deepeval.py` (`OllamaJudgeLLM` wrapper, `FaithfulnessMetric`, `AnswerRelevancyMetric`, threshold `0.5`). Inspect scores, reasons, and Phoenix traces (`rag.embed`, `rag.retrieve`, `rag.generate`). | Clean run without `ReadTimeout`/HTTP `500`; every failure tagged as **retrieval miss**, **generation/hallucination**, or **1B judge/JSON quirk**. | **Next** (first run hit timeout/500; manual `/ask` exposed refund hallucination & `travel_reimbursement_policy.md` truncation) |
| **Phase 2: Grounded Dataset Expansion** | Fix truncated `****` fields in `travel_reimbursement_policy.md`; replace placeholder `expected_output` values with exact facts from `app/docs/*.md`; add multi-chunk, synonym, near-duplicate, and out-of-scope refusal cases (e.g., refund policy). | Every `expected_sources` matches a real file in `app/docs/`; out-of-scope cases assert safe abstention. | **Planned** |
| **Phase 3: Retrieval + Generation Metric Coverage** | Expand `test_rag_deepeval.py` to separate retriever vs. generator quality: add `ContextualPrecisionMetric`, `ContextualRecallMetric`, and `ContextualRelevancyMetric` alongside `FaithfulnessMetric` / `AnswerRelevancyMetric`, plus a deterministic or `GEval` citation check. | Both retrieval ranking and answer grounding have explicit thresholds and failure reasons. | **Planned** |
| **Phase 4: Judge Calibration & Stability** | Pin `temperature=0`, verify structured JSON schema reliability on `llama3.2:1b`, set repeatable CPU timeouts, and run repeat checks (or compare against a larger local model if RAM permits) to measure verdict flip rate. | Pass/fail verdicts are repeatable across identical RAG outputs and documented as calibrated against manual spot-checks. | **Planned** |
| **Phase 5: Artifacts, Baselines & Adversarial Tests** | Save structured JSON/Markdown run summaries (gitignored if noisy, plus one small committed baseline snapshot) and add negative/adversarial cases (prompt injection, empty retrieval context, `top_k` boundaries). | Before/after diffs can be shown when chunking, retrieval, or system prompts change. | **Planned** |
| **Phase 6: CI / Quality Gate** | Add a GitHub Actions workflow using `deepeval test run` (native pytest runner) with pass/fail thresholds and artifact uploads. Use a mocked/fixture mode for hosted CI if Ollama isn't pre-warmed; run full live Ollama evals in Codespaces. | PRs/pushes surface evaluation status cleanly without secrets or timeouts. | **Planned** |
| **Phase 7: Documentation & Handoff** | Update root `README.md` with exact commands, metric thresholds, 1B local-judge limitations, and Phoenix trace cross-links. Close DeepEval phase and transition to **Promptfoo** and **Ragas**. | Anyone learning evals can reproduce the suite and understand its trade-offs in under 2 minutes. | **Planned** |

---

## 3. Explicitly Excluded / Out-of-Scope Phases (and Why)
To keep this plan focused on a zero-spend, single-turn local RAG repo, the following DeepEval capabilities are **intentionally not covered** here:
1. **Confident AI Cloud Platform & Dashboards:** Requires an external account/API key (`CONFIDENT_API_KEY`) and sends evaluation payloads off-device. Excluded to preserve zero-spend, fully local execution.
2. **Multi-Turn / Conversational Metrics (`KnowledgeRetentionMetric`, `RoleAdherenceMetric`, `ConversationCompletenessMetric`):** The current FastAPI RAG app is a stateless single-turn `/ask` endpoint, not a multi-turn chatbot.
3. **Agentic / Tool-Use Trajectory Metrics (`ToolCorrectnessMetric`, `TaskCompletionMetric`):** The app executes a fixed RAG pipeline (embed -> retrieve -> generate), not autonomous tool-calling agents.
4. **Multimodal Metrics (Image/PDF trace scoring):** The corpus in `app/docs/` is plain Markdown (`.md`) text only.
5. **Paid Frontier Judge Models (OpenAI / Anthropic / Gemini APIs):** Excluded by the zero-spend local Ollama constraint; noted only as a future upgrade path if calibrating beyond `llama3.2:1b`.