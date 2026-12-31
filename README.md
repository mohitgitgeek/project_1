# TDS Virtual TA (`project_1`)

A Retrieval-Augmented Generation (RAG) API built for the **Tools in Data Science (TDS)** course (IIT Madras BS in Data Science). It answers student questions (with optional base64 screenshot attachments) using course documentation (`tds.s-anand.net`) and Discourse forum posts (`discourse.onlinedegree.iitm.ac.in`), returning structured JSON answers with grounded source links within the 30-second evaluation deadline.

## Repository Structure

| File | Purpose |
| --- | --- |
| `app.py` | FastAPI service with cached vectorized hybrid retrieval (cosine similarity + IDF lexical boost), Discourse reply-thread enrichment, multimodal image handling, and structured JSON generation. |
| `knowledge_base.db` | SQLite knowledge base (~37 MB) containing 4,070 Discourse chunks and 420 course markdown chunks (104 documents) with compact `float32` binary embeddings and lookup indexes. |
| `requirements.txt` | Minimal runtime Python dependencies. |
| `vercel.json` | Vercel `@vercel/python` routing configuration pointing all requests to `app.py`. |
| `project-tds-virtual-ta-promptfoo.yaml` | Sample Promptfoo evaluation configuration and test cases. |
| `project-tds-virtual-ta-q1.webp` | Sample screenshot attachment used in Promptfoo test 1. |
| `LICENSE` | MIT License. |

## API Specification

### Query Endpoints
`POST /query` (aliases: `POST /`, `POST /api`, `POST /api/`)

**Request JSON:**
```json
{
  "question": "I know Docker but have not used Podman before. Should I use Docker for this course?",
  "image": "<optional base64 string or data:image/...;base64,... URI>"
}
```

**Response JSON:**
```json
{
  "answer": "Detailed answer grounded in course docs and Discourse posts...",
  "links": [
    {
      "url": "https://tds.s-anand.net/#/docker?id=containers-docker-podman",
      "text": "Relevant quote or description"
    }
  ]
}
```

### Utility Endpoints
- `GET /` — Service info and available routes.
- `GET /health` — Database connectivity, API key presence, chunk counts, index load time, and Discourse date range.

---

## Step 1: Prerequisites

- **Python 3.10+**
- **Node.js / `npx`** (for running Promptfoo evaluations)
- **API Key** from one of:
  - **AI Pipe** (`API_KEY` or `AIPIPE_TOKEN`) — default base URL: `https://aipipe.org/openai/v1`
  - **OpenAI** (`OPENAI_API_KEY`) — automatically uses `https://api.openai.com/v1` when neither `API_KEY` nor `AIPIPE_TOKEN` is set

---

## Step 2: Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com/mohitgitgeek/project_1.git
   cd project_1
   ```

2. **Create and activate a virtual environment:**
   - **Windows (PowerShell):**
     ```powershell
     python -m venv .venv
     .venv\Scripts\Activate.ps1
     ```
   - **macOS / Linux:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment variables:**
   Create a `.env` file in the repo root (already gitignored):
   ```env
   API_KEY=your_aipipe_token_here
   ```
   Optional overrides:
   ```env
   # AIPIPE_TOKEN=your_aipipe_token_here
   # OPENAI_API_KEY=your_openai_api_key_here
   # API_BASE_URL=https://aipipe.org/openai/v1
   # EMBEDDING_MODEL=text-embedding-3-small
   # CHAT_MODEL=gpt-4o-mini
   # SIMILARITY_THRESHOLD=0.35
   # MAX_RESULTS=10
   # MAX_CONTEXT_CHUNKS=3
   # REQUEST_DEADLINE_SECONDS=27.0
   # DB_PATH=./knowledge_base.db
   # PORT=8000
   ```

5. **Start the server:**
   ```bash
   uvicorn app:app --host 0.0.0.0 --port 8000
   ```
   *(Or run `python app.py` directly.)*

6. **Verify locally:**
   - **Health check:**
     ```bash
     curl http://localhost:8000/health
     ```
   - **Sample query (curl):**
     ```bash
     curl -X POST http://localhost:8000/query \
       -H "Content-Type: application/json" \
       -d '{"question": "If a student scores 10/10 on GA4 as well as a bonus, how would it appear on the dashboard?"}'
     ```
   - **Sample query (PowerShell):**
     ```powershell
     $body = @{ question = "I know Docker but have not used Podman before. Should I use Docker for this course?" } | ConvertTo-Json
     Invoke-RestMethod -Uri "http://localhost:8000/query" -Method POST -ContentType "application/json" -Body $body
     ```

---

## Step 3: Deploy / Redeploy to Vercel

### Option A: Vercel Dashboard (Recommended)
1. Sign in at [vercel.com/dashboard](https://vercel.com/dashboard) with GitHub.
2. Either open your existing `project_1` project (**Settings → Environment Variables → Deployments → Redeploy**), or click **Add New… → Project** and import `mohitgitgeek/project_1` with a fresh project name (e.g., `tds-virtual-ta`).
3. Leave the root directory as `./` — Vercel automatically uses `vercel.json` (`@vercel/python` routing to `app.py`).
4. Under **Environment Variables**, add `API_KEY` (or `AIPIPE_TOKEN` / `OPENAI_API_KEY`) for **Production** (and Preview if desired).
5. Click **Deploy** and copy your live `https://<your-project>.vercel.app` URL.

### Option B: Vercel CLI
```bash
npm i -g vercel
vercel login
vercel
vercel env add API_KEY production
vercel --prod
```

### Post-Deploy Checklist
1. Open `https://<your-project>.vercel.app/health` and verify `"status": "healthy"`, `"api_key_set": true`, `"discourse_chunks": 4070`, and `"markdown_chunks": 420`.
2. Send a test `POST` request to `https://<your-project>.vercel.app/query`.
3. Update the GitHub repository **About → Website** link to your live deployment URL.

---

## Step 4: Evaluate with Promptfoo

1. Open `project-tds-virtual-ta-promptfoo.yaml` and set `providers[0].config.url` to your endpoint:
   - Local: `http://localhost:8000/query`
   - Deployed: `https://<your-project>.vercel.app/query`
2. Make sure the evaluation LLM key required by Promptfoo (e.g. `OPENAI_API_KEY`) is available in your shell if running `llm-rubric` assertions.
3. Run the evaluation suite:
   ```bash
   npx -y promptfoo eval --config project-tds-virtual-ta-promptfoo.yaml
   ```
4. Inspect results interactively (optional):
   ```bash
   npx -y promptfoo view
   ```

---

## Troubleshooting

- **`API_KEY environment variable not set`:** Ensure `API_KEY`, `AIPIPE_TOKEN`, or `OPENAI_API_KEY` is set in `.env` (local) or in Vercel **Settings → Environment Variables** (then redeploy).
- **Wrong or missing citations:** Verify `knowledge_base.db` is present alongside `app.py` and `/health` reports `markdown_chunks: 420` and `discourse_chunks: 4070`.
- **Vercel config error:** `vercel.json` uses `builds`/`routes` — do not add a `functions` block alongside `builds` (Vercel rejects configs that mix both).
- **Slow first request:** The first `/query` loads the `float32` embedding matrix and builds the in-memory IDF index once (~1–1.5s); subsequent warm queries perform search in ~10 ms.

## License

This project is licensed under the [MIT License](LICENSE).
