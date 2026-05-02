# PDF QuePRep

A FastAPI service that ingests a PDF and runs an accuracy-first pipeline to extract key concepts and generate multiple-choice questions (MCQs) from the content.

**Pipeline:** Extract → Normalize → Merge → Generate → Refine → Validate

---

## Prerequisites

| Requirement | Version |
|---|---|
| Python | 3.11+ |
| [Ollama](https://ollama.com) | latest |

Ollama must be running locally with the model you intend to use pulled:

```bash
ollama pull llama3
ollama serve
```

---

## Setup

### 1. Clone and enter the project

```bash
git clone <repo-url>
cd pdf-queprep
```

### 2. Create and activate a virtual environment

```powershell
# Windows (PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -e .
```

---

## Configuration

All settings are read from environment variables (prefix `QUEPREP_`) or a `.env` file in the project root.

| Variable | Default | Description |
|---|---|---|
| `QUEPREP_OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `QUEPREP_OLLAMA_MODEL` | `llama3` | Model name to use for generation |
| `QUEPREP_EMBEDDING_MODEL` | `all-mpnet-base-v2` | Sentence-transformers model for embeddings |
| `QUEPREP_USE_GPU` | `false` | Use CUDA GPU for embeddings when PyTorch can access CUDA (`yes`/`no`, `true`/`false`) |
| `QUEPREP_OLLAMA_TIMEOUT_SECONDS` | `120` | LLM request timeout |
| `QUEPREP_OLLAMA_NUM_CTX` | unset | Optional Ollama context window override, e.g. `2048` for faster runs |
| `QUEPREP_MAX_WORKERS` | `2` | Parallel pipeline workers |
| `QUEPREP_CHUNK_SIZE_WORDS` | `800` | Words per text chunk |
| `QUEPREP_CHUNK_OVERLAP_WORDS` | `150` | Overlap between chunks |
| `QUEPREP_DATA_DIR` | `data` | Root data directory |

Example `.env` file:

```env
QUEPREP_OLLAMA_MODEL=llama3
QUEPREP_USE_GPU=yes
QUEPREP_MAX_WORKERS=4
```

---

## Running the server

```bash
python -m uvicorn src.queprep.main:app --reload --port 8000
```

The API will be available at [http://localhost:8000](http://localhost:8000).

Interactive docs (Swagger UI): [http://localhost:8000/docs](http://localhost:8000/docs)

> **Windows note:** browse to `http://localhost:8000` or `http://127.0.0.1:8000` — `0.0.0.0` is a bind address and is not valid in a browser on Windows.

---

## API Overview

### Health check

```
GET /health
```

Returns Ollama connectivity status and store health.

### Upload a PDF

```
POST /upload
Content-Type: multipart/form-data
Body: file=<your.pdf>
```

Returns a `job_id`. Processing runs asynchronously in the background.

```bash
curl -X POST http://localhost:8000/upload \
  -F "file=@my-notes.pdf"
```

### Check job status

```
GET /jobs/{job_id}
GET /jobs              # list all jobs
```

Job statuses in order: `pending → extracting → embedding → extracting_concepts → merging_concepts → generating_mcqs → done`

### Get extracted concepts

```
GET /jobs/{job_id}/concepts
```

Available once the job reaches `generating_mcqs` or `done`.

### Get generated MCQs

```
GET /jobs/{job_id}/mcqs
GET /jobs/{job_id}/mcqs?difficulty=hard&validated_only=true
GET /jobs/{job_id}/mcqs/{mcq_id}
GET /jobs/{job_id}/mcqs/export          # download as JSON file
```

Query parameters for listing:

| Parameter | Description |
|---|---|
| `concept_id` | Filter by concept |
| `difficulty` | Filter by difficulty level |
| `validated_only` | Return only validated MCQs |

---

## Project Structure

```
pdf-queprep/
├── src/queprep/
│   ├── main.py             # FastAPI app entry point
│   ├── config.py           # Settings (pydantic-settings)
│   ├── api/
│   │   ├── router.py
│   │   └── endpoints/      # upload, jobs, concepts, mcqs
│   ├── pipeline/
│   │   ├── orchestrator.py # Runs the full pipeline
│   │   ├── extractor.py    # PDF text extraction
│   │   ├── embedder.py     # Chunk embeddings
│   │   ├── concept_extractor.py
│   │   ├── concept_merger.py
│   │   └── mcq_generator.py
│   ├── llm/
│   │   ├── client.py       # Ollama HTTP client
│   │   └── prompts.py
│   ├── models/
│   │   ├── domain.py
│   │   └── api.py
│   └── storage/
│       └── store.py        # File-backed job store
└── data/
    ├── uploads/            # Uploaded PDFs
    └── jobs/               # Persisted job state
```
