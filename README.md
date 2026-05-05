# PDF QuePRep

A FastAPI service that ingests a PDF and runs an accuracy-first pipeline to extract key concepts and generate multiple-choice questions (MCQs) from the content.

**Pipeline:** Extract → Normalize → Merge → Generate → Refine → Validate

---

## What’s new: Model failover (auto-retry on rate limits)

You can now specify a comma-separated list of models to try in order. If one model is rate-limited or fails, the service automatically switches to the next model.

Set in `.env`:

```env
QUEPREP_LLM_BACKEND=openrouter
QUEPREP_LLM_MODEL_POOL=mistralai/mistral-nemo,openai/gpt-oss-120b:free,microsoft/phi-3.5-mini-128k-instruct:free
QUEPREP_LLM_MODEL=mistralai/mistral-nemo
```

The first model is used by default; on 429/rate-limit errors it’s paused for ~60s and the next model is tried.

---

## Prerequisites

| Requirement | Version                            |
| ----------- | ---------------------------------- |
| Python      | 3.11+                              |
| Ollama      | latest, only if using local models |

For local models, Ollama must be running with the model you intend to use pulled:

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

| Variable                                            | Default                  | Description                                                                                                             |
| --------------------------------------------------- | ------------------------ | ----------------------------------------------------------------------------------------------------------------------- |
| `QUEPREP_LLM_BACKEND`                               | `ollama`                 | `ollama`, `openai`, `openrouter`, `gemini`, `anthropic`, `claude`, `krutrim`, `cerebras`, or `openai_compat`            |
| `QUEPREP_LLM_MODEL`                                 | unset                    | Cloud provider model id. Required for `openai`, `openrouter`, `gemini`, `anthropic`/`claude`, `krutrim`, and `cerebras` |
| `QUEPREP_LLM_TIMEOUT_SECONDS`                       | unset                    | Provider request timeout. Falls back to `QUEPREP_OLLAMA_TIMEOUT_SECONDS`                                                |
| `QUEPREP_LLM_MAX_TOKENS`                            | unset                    | Max generated tokens for cloud providers. Falls back to `QUEPREP_OLLAMA_NUM_CTX`                                        |
| `QUEPREP_LLM_MIN_REQUEST_INTERVAL_SECONDS`          | `0`                      | Optional delay between LLM requests; use this to stay under free-tier RPM limits                                        |
| `QUEPREP_LLM_API_URL`                               | unset                    | Base URL for `openai_compat`                                                                                            |
| `QUEPREP_LLM_API_KEY`                               | unset                    | Generic API key for `openai_compat` or as a fallback for cloud providers                                                |
| `QUEPREP_OPENAI_API_KEY` / `OPENAI_API_KEY`         | unset                    | OpenAI API key                                                                                                          |
| `QUEPREP_OPENROUTER_API_KEY` / `OPENROUTER_API_KEY` | unset                    | OpenRouter API key                                                                                                      |
| `QUEPREP_GEMINI_API_KEY` / `GEMINI_API_KEY`         | unset                    | Gemini API key                                                                                                          |
| `QUEPREP_CEREBRAS_API_KEY` / `CEREBRAS_API_KEY`     | unset                    | Cerebras Cloud API key                                                                                                  |
| `QUEPREP_ANTHROPIC_API_KEY` / `ANTHROPIC_API_KEY`   | unset                    | Anthropic/Claude API key                                                                                                |
| `QUEPREP_OLLAMA_BASE_URL`                           | `http://localhost:11434` | Ollama server URL                                                                                                       |
| `QUEPREP_OLLAMA_MODEL`                              | `qwen2.5:3b`             | Ollama model name for local generation                                                                                  |
| `QUEPREP_EMBEDDING_MODEL`                           | `all-mpnet-base-v2`      | Sentence-transformers model for embeddings                                                                              |
| `QUEPREP_USE_GPU`                                   | `false`                  | Use CUDA GPU for embeddings when PyTorch can access CUDA (`yes`/`no`, `true`/`false`)                                   |
| `QUEPREP_OLLAMA_TIMEOUT_SECONDS`                    | unset                    | Local Ollama request timeout                                                                                            |
| `QUEPREP_OLLAMA_NUM_CTX`                            | `4096`                   | Optional Ollama context window override, e.g. `2048` for faster runs                                                    |
| `QUEPREP_MAX_WORKERS`                               | `2`                      | Parallel pipeline workers                                                                                               |
| `QUEPREP_CHUNK_SIZE_WORDS`                          | `450`                    | Words per text chunk                                                                                                    |
| `QUEPREP_CHUNK_OVERLAP_WORDS`                       | `80`                     | Overlap between chunks                                                                                                  |
| `QUEPREP_CONCEPT_BATCH_SIZE`                        | `80`                     | Number of concepts per merge call                                                                                       |
| `QUEPREP_MAX_MCQ_CONCEPTS`                          | unset                    | Optional cap on how many extracted concepts become MCQs                                                                 |
| `QUEPREP_MCQ_GENERATION_MODE`                       | `full`                   | `full` uses notes/generate/harden/validate calls; `fast` uses one combined MCQ call per concept                         |
| `QUEPREP_DATA_DIR`                                  | `data`                   | Root data directory                                                                                                     |

Example `.env` files:

OpenRouter:

```env
QUEPREP_LLM_BACKEND=openrouter
OPENROUTER_API_KEY=sk-or-your-key
QUEPREP_LLM_MODEL=openai/gpt-4
QUEPREP_LLM_MAX_TOKENS=4096
```

OpenAI:

```env
QUEPREP_LLM_BACKEND=openai
OPENAI_API_KEY=sk-your-key
QUEPREP_LLM_MODEL=gpt-4o-mini
QUEPREP_LLM_MAX_TOKENS=4096
```

Krutrim:

```env
QUEPREP_LLM_BACKEND=krutrim
KRUTRIM_CLOUD_API_KEY=your-key
QUEPREP_LLM_MODEL=krutrim-spectre-v2
```

Cerebras:

```env
QUEPREP_LLM_BACKEND=cerebras
CEREBRAS_API_KEY=your-key
QUEPREP_LLM_MODEL=gpt-oss-120b
```

Claude / Anthropic:

```env
QUEPREP_LLM_BACKEND=anthropic
ANTHROPIC_API_KEY=sk-ant-your-key
QUEPREP_LLM_MODEL=claude-opus-4-1-20250805
QUEPREP_LLM_MAX_TOKENS=4096
```

Gemini:

```env
QUEPREP_LLM_BACKEND=gemini
GEMINI_API_KEY=your-key
QUEPREP_LLM_MODEL=gemini-2.5-flash-lite
QUEPREP_LLM_MAX_TOKENS=8192
QUEPREP_LLM_TIMEOUT_SECONDS=180

# Free-tier friendly profile: fewer calls, fewer rate-limit errors.
QUEPREP_LLM_MIN_REQUEST_INTERVAL_SECONDS=4.5
QUEPREP_CHUNK_SIZE_WORDS=1800
QUEPREP_CHUNK_OVERLAP_WORDS=150
QUEPREP_CONCEPT_BATCH_SIZE=120
QUEPREP_MAX_MCQ_CONCEPTS=30
```

> Note: `gemini` is a dedicated backend in this app. It uses Google Gemini's OpenAI-compatible endpoint internally, but you should set `QUEPREP_LLM_BACKEND=gemini` and `GEMINI_API_KEY`, not `openai_compat`.
> QUEPREP_MCQ_GENERATION_MODE=fast
> QUEPREP_MAX_WORKERS=1

````

Local Ollama:

```env
QUEPREP_LLM_BACKEND=ollama
QUEPREP_OLLAMA_MODEL=qwen2.5:3b
QUEPREP_USE_GPU=yes
QUEPREP_MAX_WORKERS=4
````

---

## Running the server

```bash
python -m uvicorn src.queprep.main:app --port 8000
```

If you want a single process, do not use `--reload`.

The API will be available at [http://localhost:8000](http://localhost:8000).

Interactive docs (Swagger UI): [http://localhost:8000/docs](http://localhost:8000/docs)

> **Windows note:** browse to `http://localhost:8000` or `http://127.0.0.1:8000` — `0.0.0.0` is a bind address and is not valid in a browser on Windows.

---

## API Overview

### Health check

```
GET /health
```

Returns LLM connectivity status, store health, and CUDA availability.

### Rate limits (Gemini only)

```
GET /rate-limits
```

Returns current Gemini quota usage and cooldown state.

### Upload a PDF

```
POST /upload
Content-Type: multipart/form-data
Body: file=<your.pdf>
```

Response includes a `job_id` you can use to poll status and download results.

### Job status and results

```
GET /jobs/{job_id}
```

Returns job state, progress, and downloadable artifacts (concepts, MCQs, token stats).

### List all jobs

```
GET /jobs
```

Returns a summary of all jobs on disk.

### Rate limits (all backends)

```
GET /rate-limits
```

Returns backend-specific rate-limit information (currently detailed for Gemini; other backends return minimal metadata).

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

| Parameter        | Description                |
| ---------------- | -------------------------- |
| `concept_id`     | Filter by concept          |
| `difficulty`     | Filter by difficulty level |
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
