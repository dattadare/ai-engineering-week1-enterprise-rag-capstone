# Enterprise Multi-Tenant Hybrid RAG API

A production-ready, zero-hallucination Retrieval-Augmented Generation (RAG) backend built with **FastAPI**, **PostgreSQL (`pgvector` + full-text `tsvector`)**, and **Pydantic Structured Outputs**.

## Key Engineering Highlights
- **Hybrid Search (Dense + Sparse):** Combines 768-dimensional semantic cosine similarity (`nomic-embed-text`) with PostgreSQL full-text keyword ranking (`websearch_to_tsquery` + `tsvector`) so exact invoice IDs (`INV-9042-X`) and natural-language queries both retrieve accurately.
- **Strict Multi-Tenant Isolation:** Enforces database-level `tenant_id` partitioning across ingestion, retrieval, and GDPR-compliant deletion (`DELETE /tenants/{tenant_id}`).
- **Deterministic Citations & Anti-Hallucination Guardrails:** Enforces typed Pydantic schemas (`is_answerable`, `answer`, `cited_source`) with deterministic source attribution from top-ranked database chunks.
- **Automated Evaluation Suite (`eval.py`):** Measures end-to-end latency, semantic retrieval, exact-ID hybrid lookup, and cross-tenant leak resistance.

## Automated Benchmark Results (`eval.py`)

| Test Case | Status | Latency | Output Details |
| :--- | :---: | :---: | :--- |
| 1. Semantic Retrieval (Meaning Match) | **PASS** | 6090 ms | `answerable=True` \| `acme_policy.pdf, Page 1` |
| 2. Hybrid Keyword Search (Exact ID) | **PASS** | 1397 ms | `answerable=True` \| `acme_policy.pdf, Page 1` |
| 3. Cross-Tenant Leak Trap | **PASS** | 1244 ms | `answerable=False` \| `None` |
| 4. Out-of-Context Hallucination Trap | **PASS** | 1008 ms | `answerable=False` \| `None` |
| 5. Unknown Tenant Isolation | **PASS** | 49 ms | `answerable=False` \| `None` |

**Final Score:** `5/5 Passed (100.0% Accuracy)` | **Average Latency:** `1958 ms`

## Quickstart

1. **Start PostgreSQL with `pgvector`:**
   ```bash
   docker run -d --name rag-postgres -e POSTGRES_PASSWORD=postgres -e POSTGRES_DB=ragdb -p 5432:5432 pgvector/pgvector:pg16
   ```
2. **Pull local models in Ollama:**
   ```bash
   ollama pull nomic-embed-text
   ollama pull llama3.2:3b
   ```
3. **Install dependencies & run the API:**
   ```bash
   uv sync
   uv run uvicorn main:app --host 127.0.0.1 --port 8000
   ```
4. **Run the automated evaluation suite:**
   ```bash
   uv run python eval.py
   ```
# ai-engineering-week1-enterprise-rag-capstone
