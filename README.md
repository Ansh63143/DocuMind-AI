# DocuMind AI

### AI-Powered Document Intelligence & Assessment System

[![Live Demo](https://img.shields.io/badge/Live-Demo-brightgreen?style=for-the-badge)](https://documind-aipowered.streamlit.app/)

[![GitHub](https://img.shields.io/badge/GitHub-Repository-black?style=for-the-badge&logo=github)](https://github.com/Ansh63143/DocuMind-AI)

DocuMind AI is a full-stack Python web application that enables users to upload PDF documents, index their contents with a local Retrieval-Augmented Generation (RAG) pipeline, ask grounded questions with page citations, generate multi-mode summaries, take AI-generated multiple-choice quizzes evaluated deterministically in Python, and review analytics backed by SQLite.

---

## Problem Statement

Students, engineers, and enterprise teams frequently work with dense technical PDFs—manuals, policies, architecture specs, and study guides. Reading hundreds of pages to locate specific answers, summarize key sections, or validate comprehension is slow and error-prone, while generic AI chatbots often hallucinate answers outside the source document.

## Proposed Solution

DocuMind AI combines deterministic PDF extraction, overlapping page-preserving text chunking, TF-IDF + cosine similarity retrieval, SQLite persistence, and the official Google Gen AI SDK (`google-genai`) so that every answer, summary, quiz, and document assessment is grounded in the uploaded document with transparent page references.

---

## Key Features

- **Multi-PDF Upload & Validation**: Validates file extension, 0-byte files, configurable size limit (default `15 MB`), `%PDF-` signature, SHA-256 duplicate prevention, and clear messaging for scanned/image-only PDFs.
- **Page-Preserving RAG Pipeline**: Extracts text via `pypdf`, normalizes whitespace, chunks text (~800 chars with ~120-char overlap), indexes chunks with `TfidfVectorizer`, and retrieves top-K chunks via cosine similarity.
- **Grounded AI Document Assistant**: Conversational Q&A with session chat history, supporting page badges, expandable retrieved excerpts, and prompt-injection defenses treating document text as untrusted data.
- **6 Summary Modes**: Short Summary, Detailed Summary, Bullet Point Summary, Important Concepts, Key Definitions, and Chapter-wise Summary—using map-reduce batching for larger PDFs.
- **AI Quiz Generator & Python Evaluator**: Generates 5, 10, or 15 Easy/Medium/Hard MCQs using structured JSON schemas; evaluates answers deterministically in Python with percentage scores, explanations, and improvement topics.
- **Document Intelligence Assessment**: Produces AI-estimated complexity levels, main topics, key terminology tables, and learning recommendations clearly labeled as qualitative estimates.
- **Live SaaS Dashboard**: Displays real SQLite-backed KPIs and Pandas + Streamlit visualizations.

---

## Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Frontend & UI** | Streamlit, Custom HTML/CSS (`assets/style.css`) |
| **Backend & Architecture** | Python 3.10+, Modular Service-Based Architecture |
| **Generative AI** | Google Gemini API via official `google-genai` SDK (`gemini-3.8-flash`) |
| **Document Processing** | `pypdf`, custom whitespace normalization & overlapping chunker |
| **Information Retrieval** | `scikit-learn` (`TfidfVectorizer`, `cosine_similarity`) |
| **Database & Analytics** | SQLite (`sqlite3` with foreign keys), Pandas, NumPy |
| **Validation & Testing** | Pydantic, `python-dotenv`, `pytest` |

---

## System Architecture

```mermaid
flowchart TD
    U["User (Browser / Streamlit UI)"] --> UP["Upload Documents"]
    U --> QA["AI Document Assistant"]
    U --> SUM["Document Summary & Quiz"]
    U --> DASH["Dashboard Analytics"]

    UP --> VAL["Validators (PDF Check & SHA-256)"]
    VAL --> PDF["PDF Processor (pypdf)"]
    PDF --> CHK["Text Chunker (Page-Preserving Overlap)"]
    CHK --> DB[("SQLite Database")]

    QA --> RET["TF-IDF + Cosine Similarity Retriever"]
    DB --> RET
    RET --> GEM["Gemini Service (google-genai SDK)"]
    GEM --> DB

    SUM --> DB
    SUM --> GEM
    GEM --> EVAL["Python Quiz Evaluator"]
    EVAL --> DB

    DB --> DASH
```

---

## RAG Workflow

1. **Extract**: `pypdf` reads each page (`1`-based page numbers) and cleans excess whitespace.
2. **Chunk**: Pages are split into overlapping chunks (`CHUNK_SIZE=800`, `CHUNK_OVERLAP=120`) tagged with `document_id` and `page_number`.
3. **Store**: Document metadata and chunks are persisted in SQLite (`documents`, `document_chunks`).
4. **Vectorize & Rank**: `TfidfVectorizer` transforms stored chunks and the user's question; `cosine_similarity` scores every chunk.
5. **Retrieve**: The top `K` chunks (`TOP_K_CHUNKS=4`) exceeding the minimum similarity threshold are selected.
6. **Generate**: Only retrieved excerpts—wrapped inside untrusted `<document_context>` delimiters—are sent to Gemini to generate a grounded response with page citations.

---

## Folder Structure

```text
DocuMind-AI/
├── app.py
├── requirements.txt
├── .env
├── .env.example
├── .gitignore
├── README.md
├── .streamlit/
│   └── config.toml
├── assets/
│   └── style.css
├── components/
│   ├── __init__.py
│   ├── chat_interface.py
│   ├── dashboard.py
│   ├── document_viewer.py
│   └── sidebar.py
├── config/
│   ├── __init__.py
│   └── settings.py
├── database/
│   ├── __init__.py
│   ├── db.py
│   └── models.py
├── services/
│   ├── __init__.py
│   ├── assessment_service.py
│   ├── gemini_service.py
│   ├── pdf_processor.py
│   ├── quiz_service.py
│   ├── retriever.py
│   ├── summary_service.py
│   └── text_chunker.py
├── tests/
│   ├── test_chunker.py
│   ├── test_pdf_processor.py
│   ├── test_retriever.py
│   └── test_validators.py
├── uploads/
│   └── .gitkeep
└── utils/
    ├── __init__.py
    ├── helpers.py
    └── validators.py
```

---

## Installation & Setup

### 1. Navigate to the project folder
```bash
cd DocuMind-AI
```

### 2. Create and activate a virtual environment
**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

---

## Gemini API Key Setup

1. Visit **Google AI Studio** (`https://aistudio.google.com/`) and sign in with your Google account.
2. Open **Get API key** and create a new API key.
3. Copy `.env.example` to `.env` (or edit the existing `.env` file) and paste your key:

## Supabase Multi-User Setup (PostgreSQL, Auth, RLS & Private Storage)

DocuMind AI uses **Supabase** for multi-user email/password authentication, PostgreSQL persistence with strict Row Level Security (RLS), and private per-user PDF storage.

1. Open your **Supabase Dashboard → SQL Editor** and execute [database/schema.sql](database/schema.sql). This creates:
   - Tables: `documents`, `document_chunks`, `chat_history`, `quiz_questions`, `assessment_results` (each with `user_id` + `ON DELETE CASCADE`)
   - Strict RLS policies (`auth.uid() = user_id` and parent-document ownership checks)
   - Private Storage bucket `documents-private` (`public = false`) with per-user folder policies (`<user_id>/...`)
2. Add your Supabase Project URL and **Publishable Key** (never use the `service_role` key in client code) to `.env`:

```env
GEMINI_API_KEY=your_actual_api_key_here
GEMINI_MODEL=gemini-3.8-flash
GEMINI_TIMEOUT_SECONDS=30
GEMINI_MAX_RETRIES=2
SUPABASE_URL=https://your-project-id.supabase.co
SUPABASE_KEY=sb_publishable_your_key_here
SUPABASE_BUCKET=documents-private
DATABASE_PATH=database/documind.db
MAX_UPLOAD_MB=15
CHUNK_SIZE=800
CHUNK_OVERLAP=120
TOP_K_CHUNKS=4
```

3. **Migrating existing local SQLite data:** After signing in to DocuMind AI, open **Settings → Migrate Existing Local SQLite Data** and click **Migrate Local SQLite Data to My Account**. This copies your existing documents, chunks, chat history, quizzes, assessment results, and local PDFs into your private Supabase account without deleting your local SQLite database or local PDFs.

> **Security Note:** `.env` and `.streamlit/secrets.toml` are listed in `.gitignore` so your API keys are never committed to GitHub.

---

## Deploying to Streamlit Community Cloud

1. Push the `DocuMind-AI` folder to a GitHub repository.
2. Open [Streamlit Community Cloud](https://share.streamlit.io/) and click **New app**.
3. Select your repository, branch, and set **Main file path** to `app.py` (or `DocuMind-AI/app.py` if pushed as a subfolder).
4. Open **Advanced settings → Secrets** and add:
   ```toml
   GEMINI_API_KEY = "your_actual_api_key_here"
   GEMINI_MODEL = "gemini-3.5-flash-lite"
   SUPABASE_URL = "https://your-project-id.supabase.co"
   SUPABASE_KEY = "sb_publishable_your_key_here"
   SUPABASE_BUCKET = "documents-private"
   ```
   *(DocuMind AI automatically checks both `.env`/OS environment variables and `st.secrets`.)*
5. Click **Deploy**.

---

## How to Run the Application

```bash
streamlit run app.py
```

Then open your browser to the local URL printed by Streamlit (typically `http://localhost:8501`).

---

## Testing Instructions

All unit tests run locally without requiring a paid Gemini API call:

```bash
pytest -v
```

Test coverage includes:
- PDF text extraction and page-number preservation (`tests/test_pdf_processor.py`)
- Scanned/empty/corrupted PDF error handling (`tests/test_pdf_processor.py`)
- Overlapping text chunking (`tests/test_chunker.py`)
- TF-IDF + cosine similarity ranking and missing-context handling (`tests/test_retriever.py`)
- PDF/question validation, quiz score calculation, and SQLite persistence (`tests/test_validators.py`)

---

## Screenshots

*(Add screenshots of your running DocuMind AI Dashboard, AI Document Assistant, and Quiz Evaluation views here before publishing to GitHub.)*

---

## Future Enhancements

- Optional OCR pipeline (e.g., Tesseract or multimodal PDF page ingestion) for scanned image-only PDFs.
- Hybrid semantic + TF-IDF embeddings with persistent vector indexes.
- Multi-document cross-file Q&A comparison.
- User authentication and cloud object storage (e.g., AWS S3 + PostgreSQL) for multi-tenant deployment.

---

## Author & Credits

Built as a portfolio project demonstrating full-stack Python engineering, Retrieval-Augmented Generation (RAG), SQLite data modeling, and modern SaaS UI design with Streamlit and the Google Gen AI SDK.
