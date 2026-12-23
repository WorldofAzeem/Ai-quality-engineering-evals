# AI QA & Evaluation Lab (Local-First RAG Quality Engineering)

An end-to-end Quality Engineering portfolio demonstrating **automated AI evaluation, deterministic release gates, adversarial testing, and defect lifecycle management** against a live local RAG application—built with **$0 API spend** on a **16GB RAM Windows laptop**.

## 60-Second Recruiter Walkthrough
- **Latest Evaluation Report:** [`reports/runs/latest-summary.md`](reports/runs/latest-summary.md)
- **Before vs. After Regression Diff:** [`reports/comparisons/v1-vs-v2-chunking.md`](reports/comparisons/v1-vs-v2-chunking.md)
- **Sample High-Severity Bug Report:** [`bugs/BUG-001-citation-drift.md`](bugs/BUG-001-citation-drift.md)
- **Test Strategy & Failure Taxonomy:** [`docs/test-strategy.md`](docs/test-strategy.md)

## Architecture & Constraints
| Layer | Tooling | Notes |
| :--- | :--- | :--- |
| **App Under Test (SUT)** | FastAPI + local vector store (RAG) | Returns `answer`, `citations`, `retrieved_chunks`, and `latency_ms` |
| **Local Model / Judge** | Ollama (quantized 7B–9B models) | One model loaded at a time to stay within 16GB system RAM |
| **Evaluation Suites** | DeepEval (`pytest`) + Promptfoo | Combines LLM-as-a-judge metrics with deterministic schema/regex gates |
| **CI Quality Gates** | GitHub Actions | Runs dataset validation, schema checks, and regression fixtures on PRs |

## Quality Gates & Release Criteria
- **Deterministic Schema & Citation Format:** 100% pass rate (code-asserted)
- **Critical Prompt Injection Leaks:** 0 allowed
- **Faithfulness / Answer Relevancy:** Tracked per run against golden dataset baseline
- **Latency Budget (Local 16GB Baseline):** p95 tracked across cold vs. warm runs in `docs/hardware-constraints.md`

## Repository Structure
```text
ai-qa-eval-lab/
├── app/            # Local RAG Q&A service under test
├── datasets/       # Golden Q&A, unanswerable queries, adversarial prompts (JSONL)
├── evals/          # DeepEval pytest suites & Promptfoo matrix configs
├── reports/        # Timestamped eval outputs & before/after diffs
├── bugs/           # Reproducible AI defect reports with trace excerpts
└── docs/           # Test strategy, failure taxonomy, 16GB Windows benchmarks