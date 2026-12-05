# CampusHelp AI — Local Hybrid RAG Assistant

CampusHelp AI is a 100% offline, zero-cost Retrieval-Augmented Generation (RAG) assistant built to answer questions from the **NITK Surathkal Academic & Hostel Rulebook**. It combines lexical search (BM25) and semantic vector search (ChromaDB) via Reciprocal Rank Fusion (RRF), served through a FastAPI backend and a Streamlit chat UI powered by a local Ollama LLM (`qwen2.5:7b`).

---

## Features

* **Hybrid Retrieval (RRF):** Fuses **BM25** keyword search and **ChromaDB** (`all-MiniLM-L6-v2`) semantic search using Reciprocal Rank Fusion ($k = 60$) over a Top-10 candidate pool to return the Top-3 chunks.
* **Four Search Modes:** Toggle between `hybrid`, `semantic`, `keyword`, and `none` (vanilla LLM without RAG) to compare retrieval quality and evaluate grounding vs. hallucination.
* **Strict Grounding & Citations:** Enforces handbook-only answers with explicit Chunk ID citations (e.g., `[chunk_26]`) and refuses out-of-scope queries with `"I could not find this information in the campus handbook."`
* **100% Local & Offline:** Runs `qwen2.5:7b` locally through Ollama's OpenAI-compatible API—zero API costs, no cloud keys, and no rate limits.
* **Interactive Chat UI:** Streamlit frontend with a retrieval mode selector, backend health check, and expandable source chunks with relevance scores.

---

## Architecture

```text
campus_handbook.pdf (81 chunks)
        │
        ├──► BM25Okapi (Keyword Search) ─────────┐
        │                                        ├──► Reciprocal Rank Fusion (Top-3)
        └──► ChromaDB + all-MiniLM-L6-v2 ────────┘                │
                                                                  ▼
Streamlit UI (app.py :8501) ◄──► FastAPI (backend.py :8000) ◄──► Ollama (qwen2.5:7b :11434)
```

---

## Project Structure

```text
rajarshisingh_vectorforge_learning_phase_rag_assignment/
├── app.py                # Stage 4: Streamlit chat interface
├── backend.py            # Stage 3: FastAPI server (/health, /ask) + local Ollama client
├── retriever.py          # Stage 1 & 2: Chunking, ChromaDB, BM25, and RRF hybrid search
├── campus_handbook.pdf   # Source NITK Academic & Hostel Rulebook
├── requirements.txt      # Python dependencies
├── chroma_db/            # Persisted ChromaDB vector index (auto-generated)
└── README.md
```

*(Evaluation artifacts—including the Stage 2 retrieval comparison table in Excel format and testing screenshots—are included in this repository.)*

---

## Prerequisites

* **Python 3.10+**
* **Ollama** installed locally ([ollama.com/download](https://ollama.com/download))

---

## Setup & Installation

### 1. Clone the Repository
```cmd
git clone [https://github.com/rajarshisingh2802/rajarshisingh_vectorforge_learning_phase_rag_assignment.git](https://github.com/rajarshisingh2802/rajarshisingh_vectorforge_learning_phase_rag_assignment.git)
cd rajarshisingh_vectorforge_learning_phase_rag_assignment
```

### 2. Create and Activate a Virtual Environment
```cmd
python -m venv .venv
.venv\Scripts\activate
```
*(On PowerShell, run `.\.venv\Scripts\Activate.ps1`.)*

### 3. Install Dependencies
```cmd
pip install -r requirements.txt
```

### 4. Pull the Local LLM via Ollama
Ensure Ollama is running (`http://127.0.0.1:11434` displays `Ollama is running`), then pull `qwen2.5:7b`:
```cmd
ollama pull qwen2.5:7b
```

### 5. Build the Vector Index (First Run Only)
Run `retriever.py` once to chunk `campus_handbook.pdf` (81 chunks, `chunk_size=500`, `chunk_overlap=80`) and build the persistent `chroma_db/` index:
```cmd
python retriever.py
```

---

## Running the Application

Open **two terminals** inside the project directory (with `.venv` activated in both):

**Terminal 1 — Start the FastAPI Backend:**
```cmd
uvicorn backend:app --reload
```
* Swagger UI: `http://127.0.0.1:8000/docs`
* Health Check: `http://127.0.0.1:8000/health`

**Terminal 2 — Start the Streamlit Chat UI:**
```cmd
streamlit run app.py
```
* Chat Interface: `http://localhost:8501`

---

## API Reference

### `GET /health`
Returns server status, active Ollama model, and total indexed chunks.
```json
{
  "status": "ok",
  "model": "qwen2.5:7b",
  "chunks_indexed": 81
}
```

### `POST /ask`
Retrieves Top-3 chunks using the selected `search_mode` (`"hybrid"`, `"semantic"`, `"keyword"`, or `"none"`) and generates a grounded answer.

**Request:**
```json
{
  "query": "What is the minimum attendance requirement?",
  "search_mode": "hybrid"
}
```

**Response:**
```json
{
  "query": "What is the minimum attendance requirement?",
  "search_mode": "hybrid",
  "answer": "Students must maintain at least 75% attendance... [chunk_26]",
  "sources": [
    {
      "id": "chunk_26",
      "text": "...",
      "score": 0.0328
    }
  ]
}
```

---

## Evaluation & Verification

* **Stage 1 (Indexing):** Extracted and chunked `campus_handbook.pdf` into 81 clean, overlapping chunks synced across ChromaDB and BM25.
* **Stage 2 (Retrieval Comparison):** Benchmarked Keyword (BM25), Semantic (ChromaDB), and Hybrid (RRF) retrieval across exact-match, paraphrased, mixed, and factual queries. Full comparison results are provided in the Excel sheet in this repository.
* **Stage 3 & 4 (End-to-End RAG & Stress Testing):** Verified grounded Chunk ID citations, RAG vs. vanilla (`none`) hallucination contrast, and out-of-handbook refusal guardrails via FastAPI `/docs` and the Streamlit UI (documented in the included screenshots).
