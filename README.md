# AI Email Agent — Velozity Global Developer Test

A runnable Python AI Email Agent that ingests `.eml` / `.mbox` emails, extracts text from **PDF, CSV, and XLSX** attachments, classifies emails into **7 standard folders + YAML-defined custom categories** with confidence scores and a **Needs review** queue, and provides **hybrid natural language search** (SQLite FTS5 BM25 + TF-IDF semantic similarity + structured filters) through a Streamlit web dashboard.

---

## Architecture

```text
  .eml / .mbox files (224 emails, 36 attachments)
            │
            ▼
   src/ingestion.py  ──►  src/attachment_parser.py (PyMuPDF / Pandas / OpenPyXL)
            │
            ▼
   src/classifier.py ◄──  config.yaml (categories + threshold) + src/llm_provider.py
            │              (OpenAI / Anthropic / Gemini / Ollama / rule-based fallback)
            ▼
   src/database.py (SQLite + FTS5 full-text index + extracted amounts & metadata)
            │
            ▼
   src/search_agent.py (Hybrid FTS5 BM25 + TF-IDF Cosine + structured filters)
            │
            ▼
   app.py (Streamlit Dashboard: Search · Folders & Reader · YAML Config)
```

---

## Quick Start

### Option 1: Docker Compose (One Command)

```bash
cp .env.example .env   # Optional: add OPENAI_API_KEY, ANTHROPIC_API_KEY, or GEMINI_API_KEY
docker compose up --build
```

Open **http://localhost:8501**. On first launch, the container automatically generates the synthetic dataset (224 emails, 36 attachments), ingests it, classifies it, and builds the FTS5 index.

### Option 2: Local Python

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env           # Optional
python scripts/generate_dataset.py
streamlit run app.py
```

---

## Dynamic Categories (No Code Changes Required)

Edit `config.yaml` to add, modify, or remove any category:

```yaml
classification:
  confidence_threshold: 0.65
  needs_review_folder: "Needs review"
  categories:
    - name: Legal
      description: "Contracts, NDAs, legal notices, compliance reviews and signature requests"
```

After saving `config.yaml`, click **Re-classify DB Only (Apply YAML Changes)** in the Streamlit sidebar. The classifier dynamically uses both explicit `keywords` (when supplied) and description/name tokens—even a category defined with only `name` and `description` works immediately. Any email whose confidence falls below `confidence_threshold` is routed to **`Needs review`**.

---

## Natural Language Search

Instead of relying purely on an LLM to scan emails, `src/search_agent.py` combines three layers:

1. **Structured Intent Parser**: extracts monetary bounds (`above 5,000`), relative date windows (`last month`), attachment requirements, folder hints, and cross-department vendor patterns (`Finance and operations sent to same vendor`).
2. **SQLite FTS5 Full-Text Retrieval**: BM25-weighted search across subject, sender, recipient, body, and extracted attachment text.
3. **Semantic Similarity**: TF-IDF n-gram cosine similarity blended with BM25 scores (`bm25_weight: 0.55`, `semantic_weight: 0.45`).

Each search returns the **top 5 results** with Subject, Sender, Recipient, Date, Folder, Confidence, relevant snippet (prioritizing matched attachment text), and a **Why it matched** explanation.

---

## Running Tests

```bash
python -m unittest discover -s tests -v
# or with pytest:
pytest -v
```

Test coverage:
- `tests/test_ingestion.py`: monetary extraction, `.eml` parsing, PDF/CSV/XLSX attachment extraction
- `tests/test_classifier.py`: standard category classification, YAML custom `Legal` category, brand-new zero-code YAML category, low-confidence `Needs review` routing
- `tests/test_search.py`: all 5 required natural language search queries

---

## Production Scaling Architecture: 400,000 Emails/Day

**Throughput baseline:**
- `400,000 emails / 86,400 seconds ≈ 4.63 emails/sec` average
- Assuming 5×–10× business-hour burst traffic: **~25–50 emails/sec** peak ingestion capacity

SQLite works well for the MVP, but production at 400k emails/day requires decoupled, horizontally scalable components:

| Layer | Production Component | Purpose |
| --- | --- | --- |
| **Email Connectors** | Microsoft Graph API (M365) & Gmail API | Webhook notifications + delta/history cursor sync |
| **Ingestion Queue** | Apache Kafka / AWS SQS | Absorb burst traffic, provide backpressure & replay |
| **Object Storage** | Amazon S3 / GCS (AES-256) | Store raw `.eml` and attachments (lifecycle tiered) |
| **Metadata DB** | PostgreSQL (partitioned by tenant/month) | Email metadata, audit logs, folder rules, RBAC |
| **Search & Vector** | OpenSearch (BM25 + k-NN) or pgvector | Hybrid full-text + semantic retrieval at scale |
| **Workers** | Celery / Kubernetes workers (autoscaled) | Attachment OCR/parsing, classification, embeddings |
| **Caching** | Redis | Hot folder counts, query cache, rate limiting |
| **Reliability & Security** | DLQ, exponential backoff, OpenTelemetry, KMS | Retries, poison-pill isolation, tenant isolation |

---

## LLM Cost Estimation Methodology

Assuming **1,000 input tokens** and **100 output tokens** per email:
- Per **1,000 emails**: `1.0M` input tokens + `0.1M` output tokens
- Cost per 1,000 emails:

\[
\text{Cost}_{1k} = 1.0 \cdot P_{\text{in}} + 0.1 \cdot P_{\text{out}}
\]

- Monthly volume at 400,000 emails/day = **12,000,000 emails/month** (`12,000 × Cost_1k`).

### Example Estimate (check provider pricing page before production budgeting)

| Provider / Model | Example Input ($/1M) | Example Output ($/1M) | Est. per 1,000 emails | Est. per 400k/day (monthly) |
| --- | --- | --- | --- | --- |
| OpenAI `gpt-4o-mini` | $0.15 | $0.60 | $0.21 | $2,520 |
| Rule-based / Local Ollama | $0.00 API | $0.00 API | $0.00 API (+ infra) | Infra only (~$150–$600/mo GPU/CPU) |

*Note: Pricing figures above are illustrative reference rates (verify live provider pricing dates before committing budget). Add ~10–15% buffer for retries and optional embedding generation. Running a deterministic rule-based fast-path first (sending only low-confidence emails to the LLM) typically cuts LLM API spend by 60–80%.*

---

## Verified Test Results

- **Docker Compose:** `docker compose up --build -d` succeeded (Python 3.11-slim, healthy on port `8501`).
- **Dataset:** 224 synthetic `.eml` emails, 36 parsed PDF/CSV/XLSX attachments, average confidence `0.92`, `12` routed to `Needs review`.
- **Unit Tests:** `11/11` passed both locally and inside Docker (`docker compose exec -T ai-email-agent pytest -v`).
- **5 Required NL Queries:** All 5 verified with accurate top-5 results and match explanations.
- **Zero-Code Custom Category:** Verified adding a new YAML category (`Compliance`, no keywords, no code edits) classifies accurately (`0.85` confidence).

## Hours & Tools Disclosure

- **Estimated hours spent:** ~_[fill in your actual hours, e.g., 6 hours]_
- **Tools used:** Python 3.11, Streamlit, SQLite FTS5, PyMuPDF, Pandas, OpenPyXL, scikit-learn, PyYAML, Docker Compose, GitHub, and AI coding assistance (Antigravity).
- **Data safety:** Only synthetic `.eml` emails and generated PDF/CSV/XLSX attachments are used; no personal email data or API secrets are committed.

## Submission Checklist

- [x] 200+ synthetic sample emails (224 generated by `scripts/generate_dataset.py`)
- [x] 20+ PDF, CSV, and XLSX attachments (36 generated & extracted)
- [x] All 7 standard folders (`Finance`, `Operations`, `Vendors`, `HR`, `Sales`, `Support`, `Promotions`)
- [x] Custom category (`Legal`) configured purely via `config.yaml`
- [x] Confidence score & `Needs review` queue below threshold
- [x] Hybrid search across email bodies + extracted attachment text
- [x] Top 5 results with snippet & `Why it matched` explanation
- [x] One-command `docker compose up --build` (verified healthy on `http://localhost:8501`)
- [x] LLM provider selectable through `config.yaml` / `.env`
- [x] README with architecture, scaling write-up & LLM cost formula
- [x] 3 automated test modules (`11/11` tests passing locally & in Docker)
- [ ] 5-minute screen recording (record while demoing `http://localhost:8501`)
- [ ] GitHub repository URL & final submission email
