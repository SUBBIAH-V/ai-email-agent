# Ready-to-Send Submission Message (Velozity Global)

**Subject:** AI Email Agent Developer Test Submission — [Your Name]

Hello Velozity Global Team,

Please find my submission for the **AI Email Agent** engineering assignment below:

- **GitHub Repository:** `<PASTE_GITHUB_REPO_URL>`
- **5-Minute Demo Video:** `<PASTE_RECORDING_LINK>`

### What Is Included
- **Email Ingestion & Attachment Parsing:** Parses `.eml`/`.mbox` files and extracts text from **PDF (PyMuPDF)**, **CSV (Pandas)**, and **XLSX (OpenPyXL)** attachments, plus monetary amounts (including decimals).
- **Dynamic Classification (`config.yaml`):** Sorts emails into all **7 standard folders** (`Finance`, `Operations`, `Vendors`, `HR`, `Sales`, `Support`, `Promotions`), a **YAML-configured custom category (`Legal`)** with zero code changes, and a **`Needs review`** queue for confidence below `0.65`.
- **Configurable LLM Provider:** Supports OpenAI, Anthropic, Gemini, Ollama, or deterministic `rule_based` fallback via `config.yaml` / `.env`.
- **Hybrid Natural Language Search:** Combines **SQLite FTS5 (BM25)**, **TF-IDF cosine similarity**, and structured filters (amounts, dates, attachments, cross-department shared vendor), returning the **top 5 results** with snippets and match explanations.
- **One-Command Docker Startup:** `docker compose up --build` starts the Streamlit dashboard cleanly at `http://localhost:8501` (verified healthy).
- **Tests:** 3 test modules (`11/11` tests passing locally and inside Docker).
- **Scaling & Cost Write-Up:** Included in `README.md` for **400,000 emails/day** (~4.63 emails/sec avg) plus the per-1,000-email LLM cost formula.

### Dataset Summary
- **224** synthetic `.eml` emails (no personal email data included)
- **36** PDF, CSV, and XLSX attachments
- **12** ambiguous emails routed to `Needs review`
- Average classification confidence: **0.92**

### Hours & Tools Disclosure
- **Hours spent:** `<YOUR_ACTUAL_HOURS>`
- **Tools used:** Python 3.11, Streamlit, SQLite FTS5, PyMuPDF, Pandas, OpenPyXL, scikit-learn, PyYAML, Docker Compose, GitHub, and AI coding assistance (Antigravity).

Thank you for reviewing my submission. I look forward to discussing the architecture, search ranking, and scaling trade-offs in the technical interview.

Best regards,  
[Your Name]
