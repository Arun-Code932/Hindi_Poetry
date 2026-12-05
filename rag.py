"""Core RAG logic for Hindi Poetry Explorer.

Pipeline: load verses -> embed (Gemini embeddings) -> store in Chroma ->
retrieve top-k -> prompt an LLM for a grounded, structured JSON answer.
Models are auto-discovered from the Gemini API so the app keeps working when
Google retires a model name. Override with EMBED_MODEL / GEMINI_MODEL.
"""
import json
import os
import re
import uuid
from pathlib import Path

import requests
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

API = "https://generativelanguage.googleapis.com/v1beta"
DATA_FILE = Path(__file__).parent / "data" / "poems.json"
BAD_WORDS = ("preview", "exp", "image", "live", "tts", "audio", "thinking", "vision", "robotics", "computer")

SYSTEM_PROMPT = (
    "You are Hindi Poetry Explorer, an assistant for Hindi dohas and poems. "
    "Answer ONLY from the numbered verses in the context. If they do not answer the question, say so. "
    "Reply in the language of the question: Hindi in Devanagari if the user wrote Hindi, otherwise English. "
    "Keep the answer short and mention the poet. "
    'Return JSON only: {"answer": "<text>", "sources": [<numbers of the verses you used>]}.'
)


class GeminiError(RuntimeError):
    pass


def _headers():
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise GeminiError("GEMINI_API_KEY is not set.")
    return {"x-goog-api-key": key, "Content-Type": "application/json"}


def _post(path, body, timeout=30):
    try:
        r = requests.post(f"{API}/{path}", headers=_headers(), json=body, timeout=timeout)
    except requests.RequestException as e:
        raise GeminiError(f"Network problem calling {path.split(':')[0]}: {type(e).__name__}")
    if r.status_code != 200:
        raise GeminiError(f"Gemini API error {r.status_code}: {r.text[:300]}")
    return r.json()


def _list_models():
    out, token = [], None
    while True:
        params = {"pageSize": 200}
        if token:
            params["pageToken"] = token
        r = requests.get(f"{API}/models", headers=_headers(), params=params, timeout=30)
        if r.status_code != 200:
            raise GeminiError(f"Could not list models ({r.status_code}): {r.text[:300]}")
        j = r.json()
        out += j.get("models", [])
        token = j.get("nextPageToken")
        if not token:
            return out


def _version(name):
    m = re.search(r"gemini-(\d+(?:\.\d+)?)", name)
    return float(m.group(1)) if m else 0.0


_cache = {}


def _candidates():
    """Return (embedding_candidates, generation_candidates), best first."""
    if _cache:
        return _cache["emb"], _cache["gen"]
    emb_env, gen_env = os.environ.get("EMBED_MODEL"), os.environ.get("GEMINI_MODEL")
    emb, gen = ([emb_env] if emb_env else []), ([gen_env] if gen_env else [])
    if not (emb_env and gen_env):
        models = _list_models()
        names = lambda method: [m["name"].split("/")[-1] for m in models if method in m.get("supportedGenerationMethods", [])]
        e = [n for n in names("embedContent") if "embedding" in n]
        e = sorted([n for n in e if not any(b in n for b in BAD_WORDS)] or e, reverse=True)
        g = [n for n in names("generateContent") if re.fullmatch(r"gemini-\d+(\.\d+)?-flash(-lite)?", n)]
        g = sorted(g, key=lambda n: ("lite" in n, _version(n)), reverse=True)
        emb += [n for n in e if n not in emb]
        gen += [n for n in g if n not in gen]
    if not emb or not gen:
        raise GeminiError("No usable Gemini models found for this API key.")
    _cache.update(emb=emb, gen=gen)
    return emb, gen


class GeminiEmbeddings(Embeddings):
    """LangChain-compatible embeddings backed by the Gemini REST API."""

    def __init__(self, model):
        self.model = model

    def _one(self, text, task):
        body = {"model": f"models/{self.model}", "content": {"parts": [{"text": text}]}}
        try:
            j = _post(f"models/{self.model}:embedContent", {**body, "taskType": task})
        except GeminiError:
            j = _post(f"models/{self.model}:embedContent", body)
        return j["embedding"]["values"]

    def embed_documents(self, texts):
        return [self._one(t, "RETRIEVAL_DOCUMENT") for t in texts]

    def embed_query(self, text):
        return self._one(text, "RETRIEVAL_QUERY")


def get_embedder():
    last = None
    for name in _candidates()[0]:
        try:
            emb = GeminiEmbeddings(name)
            emb.embed_query("test")
            return emb
        except GeminiError as e:
            last = e
    raise GeminiError(f"No embedding model worked. Last error: {last}")


def load_documents():
    rows = json.loads(DATA_FILE.read_text(encoding="utf-8"))
    docs = []
    for i, r in enumerate(rows, 1):
        themes = ", ".join(r["themes"])
        text = f"{r['verse']}\nMeaning: {r['meaning']}\nThemes: {themes}"
        docs.append(Document(page_content=text, metadata={
            "id": i, "poet": r["poet"], "verse": r["verse"], "meaning": r["meaning"], "themes": themes}))
    return docs


def build_store():
    """Embed every verse and index it in an in-memory Chroma collection."""
    return Chroma.from_documents(load_documents(), get_embedder(), collection_name=f"poems_{uuid.uuid4().hex[:8]}")


def _generate(prompt):
    last = None
    for name in _candidates()[1][:4]:
        try:
            j = _post(f"models/{name}:generateContent", {
                "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": 0.2, "maxOutputTokens": 800, "responseMimeType": "application/json"}}, timeout=25)
            parts = j["candidates"][0]["content"]["parts"]
            return "".join(p.get("text", "") for p in parts), name
        except (GeminiError, KeyError, IndexError) as e:
            last = e
    raise GeminiError(f"No generation model worked. Last error: {last}")


def answer(store, question, k=4):
    hits = store.similarity_search_with_score(question, k=k)
    context = "\n\n".join(
        f"[{n}] {d.metadata['poet']}:\n{d.metadata['verse']}\nMeaning: {d.metadata['meaning']}"
        for n, (d, _) in enumerate(hits, 1))
    raw, model = _generate(f"Context verses:\n{context}\n\nQuestion: {question}")
    try:
        data = json.loads(raw)
        text = str(data.get("answer", "")).strip() or raw
        used = [int(x) for x in data.get("sources", []) if 1 <= int(x) <= len(hits)]
    except (ValueError, TypeError, AttributeError):
        text, used = raw, list(range(1, len(hits) + 1))
    return {"answer": text, "sources": [hits[n - 1][0].metadata for n in dict.fromkeys(used)] or [h[0].metadata for h in hits], "model": model}
