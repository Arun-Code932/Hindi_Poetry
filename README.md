# Hindi Poetry Explorer

A bilingual (Hindi/English) RAG assistant that answers questions about Hindi dohas by Kabir, Rahim and Tulsidas. Every answer is grounded in retrieved verses and shows its sources.

## How it works

```
question -> embed (Gemini) -> Chroma top-k verses -> prompt + context -> LLM -> JSON answer + cited verses -> Streamlit chat
```

- **Data:** `data/poems.json`, one verse per entry with poet, English meaning and themes. Each verse is one chunk, and the embedded text includes the meaning so English queries find Hindi verses.
- **Embeddings:** Gemini embeddings behind a LangChain `Embeddings` class (`rag.py`).
- **Vector store:** ChromaDB through `langchain-chroma`, rebuilt in memory at start-up.
- **Generation:** Gemini Flash with structured JSON output (`answer` plus `sources`).
- **Resilience:** models are auto-discovered from the Gemini API, so a retired model name does not break the app. Pin them with `EMBED_MODEL` and `GEMINI_MODEL` if you prefer.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
export GEMINI_API_KEY=your_key   # Windows PowerShell: $env:GEMINI_API_KEY="your_key"
streamlit run app.py
```

Get a free key from Google AI Studio.

## Add more poems

Append entries to `data/poems.json` (same fields). Use only public-domain works or your own poems, and check each verse against a reliable edition before adding it.

## Deploy on Render

1. Push this folder to a GitHub repository.
2. On render.com choose **New > Web Service** (or **Blueprint**, which reads `render.yaml`) and connect the repo.
3. Build command: `pip install -r requirements.txt`
4. Start command: `streamlit run app.py --server.port $PORT --server.address 0.0.0.0 --server.headless true`
5. Add the environment variable `GEMINI_API_KEY`.
6. Deploy. The free plan sleeps after inactivity, so the first visit can take about a minute.

## Project layout

```
app.py            Streamlit chat UI
rag.py            retrieval and generation logic
data/poems.json   verse corpus
render.yaml       Render blueprint
requirements.txt  dependencies
```
