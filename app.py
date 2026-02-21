"""
FastAPI backend for the Actian VectorAI DB movie-review demo.

Endpoints:
  GET  /movies/{movie_id}/top-chunks     — vector-search for top 5 review chunks
  POST /movies/{movie_id}/generate-ending — use top 3 chunks, call Gemini, return 3 alternate endings

When Actian is unreachable, falls back to MOCK MODE using t25_critic_reviews.json.
"""

import json
import os
import re
from pathlib import Path

from dotenv import load_dotenv
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sentence_transformers import SentenceTransformer
from cortex import CortexClient, DistanceMetric
from cortex.filters import Filter, Field

load_dotenv(Path(__file__).parent / ".env")

ACTIAN_ADDRESS = "127.0.0.1:50051"
COLLECTION = "review_chunks"
DIMENSION = 384
DATA_FILE = Path(__file__).parent.parent / "t25_critic_reviews.json"

FIXED_QUERY = "ending rushed plot holes unsatisfying resolution"

model: SentenceTransformer | None = None
client: CortexClient | None = None
mock_chunks: list[dict] = []  # Used when Actian unavailable


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, client, mock_chunks
    print("Loading embedding model...")
    model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    print("Connecting to Actian VectorAI DB...")
    try:
        client = CortexClient(ACTIAN_ADDRESS)
        client.connect()
        version, _ = client.health_check()
        print(f"Connected — {version}")
    except Exception as e:
        client = None
        with open(DATA_FILE) as f:
            mock_chunks = json.load(f)
        print(f"WARNING: Actian unreachable at {ACTIAN_ADDRESS}: {e}")
        print("MOCK MODE: Using t25_critic_reviews.json — endpoints will work with local data.")
    yield
    if client is not None:
        client.close()
        print("Disconnected from Actian VectorAI DB")


app = FastAPI(title="Movie Review Demo", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class GenerateRequest(BaseModel):
    chunk_id: int | None = None
    chunk_index: int | None = None  # 0-4: index into top-chunks for this movie (use if frontend sends array index)


class ChunkResponse(BaseModel):
    chunk_id: int
    text: str
    score: float


class AlternateEnding(BaseModel):
    option: int
    ending: str
    based_on_chunk_id: int


class GenerateResponse(BaseModel):
    evidence_chunks: list[dict]
    alternate_endings: list[AlternateEnding]


@app.get("/movies/{movie_id}/top-chunks", response_model=list[ChunkResponse])
def get_top_chunks(movie_id: str):
    """Embed a fixed critical query, vector-search Actian, filter by movie_id, return top 5. movie_id can be IMDb ID (tt1234567) or title."""
    chunks_for_movie = _chunks_for_movie(movie_id) if client is None else None

    if client is not None:
        query_vector = model.encode(FIXED_QUERY, normalize_embeddings=True).tolist()
        movie_filter = Filter().must(Field("movie_id").eq(movie_id))
        results = client.search(
            COLLECTION,
            query=query_vector,
            top_k=5,
            filter=movie_filter,
            with_payload=True,
        )
        if not results:
            raise HTTPException(status_code=404, detail=f"No chunks found for movie_id={movie_id}")
        return [
            ChunkResponse(chunk_id=r.id, text=r.payload["text"], score=round(r.score, 4))
            for r in results
        ]

    # MOCK MODE: in-memory vector similarity
    if not chunks_for_movie:
        raise HTTPException(status_code=404, detail=f"No chunks found for movie_id={movie_id}")
    query_emb = model.encode(FIXED_QUERY, normalize_embeddings=True)
    texts = [c["text"] for c in chunks_for_movie]
    chunk_embs = model.encode(texts, normalize_embeddings=True)
    scores = (chunk_embs @ query_emb).tolist()
    ranked = sorted(zip(chunks_for_movie, scores), key=lambda x: -x[1])[:5]
    return [
        ChunkResponse(chunk_id=c["chunk_id"], text=c["text"], score=round(s, 4))
        for c, s in ranked
    ]


def _chunks_for_movie(movie_id: str) -> list[dict]:
    """Get chunks for a movie by IMDb ID (tt1234567) or by title (case-insensitive partial match)."""
    movie_id_clean = (movie_id or "").strip()
    if not movie_id_clean:
        return []
    # IMDb ID format: tt + digits
    if movie_id_clean.startswith("tt") and movie_id_clean[2:].isdigit():
        return [c for c in mock_chunks if c.get("movie_id") == movie_id_clean]
    # Otherwise treat as title (case-insensitive partial match)
    lower = movie_id_clean.lower()
    return [c for c in mock_chunks if lower in (c.get("title") or "").lower()]


def _get_top_3_chunks(movie_id: str, seed_chunk: dict) -> list[dict]:
    """Get top 3 most similar chunks including the seed (for mock mode)."""
    chunks_for_movie = _chunks_for_movie(movie_id)
    if not chunks_for_movie:
        return [seed_chunk]
    query_emb = model.encode(seed_chunk["text"], normalize_embeddings=True)
    texts = [c["text"] for c in chunks_for_movie]
    chunk_embs = model.encode(texts, normalize_embeddings=True)
    scores = (chunk_embs @ query_emb).tolist()
    ranked = sorted(zip(chunks_for_movie, scores), key=lambda x: -x[1])[:3]
    return [c for c, _ in ranked]


def _call_gemini_for_endings(chunks: list[dict]) -> list[AlternateEnding]:
    """Call Gemini to generate 3 alternate endings based on the 3 chunks."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise HTTPException(
            status_code=503,
            detail="GEMINI_API_KEY not set. Add it to .env or export GEMINI_API_KEY=your_key",
        )
    import google.generativeai as genai
    genai.configure(api_key=api_key)
    model_gemini = genai.GenerativeModel("gemini-2.5-flash")

    context = "\n\n".join(
        f"Excerpt {i+1} (chunk_id={c['chunk_id']}): {c['text']}"
        for i, c in enumerate(chunks[:3])
    )

    prompt = f"""You are a creative screenwriter. Here are 3 critic review excerpts about a film:

{context}

Generate exactly 3 SHORT alternate ending options (2-4 sentences each) that address these reviewers' concerns. Each ending should be grounded in the corresponding excerpt. Use this exact format:

OPTION 1: [your ending here]
OPTION 2: [your ending here]
OPTION 3: [your ending here]
"""

    try:
        response = model_gemini.generate_content(prompt)
        text = response.text
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Gemini API error: {e}")

    # Parse OPTION 1:, OPTION 2:, OPTION 3:
    options = []
    for i in range(1, 4):
        m = re.search(rf"OPTION {i}:\s*(.+?)(?=OPTION \d+:|$)", text, re.DOTALL | re.IGNORECASE)
        ending = m.group(1).strip() if m else text.strip()
        chunk_id = chunks[i - 1]["chunk_id"] if i <= len(chunks) else chunks[0]["chunk_id"]
        options.append(AlternateEnding(option=i, ending=ending, based_on_chunk_id=chunk_id))

    return options


def _get_top5_for_movie(movie_id: str) -> list[dict]:
    """Get top 5 chunks for a movie (same logic as get_top_chunks, returns raw chunks)."""
    chunks_for_movie = _chunks_for_movie(movie_id)
    if not chunks_for_movie:
        return []
    query_emb = model.encode(FIXED_QUERY, normalize_embeddings=True)
    texts = [c["text"] for c in chunks_for_movie]
    chunk_embs = model.encode(texts, normalize_embeddings=True)
    scores = (chunk_embs @ query_emb).tolist()
    ranked = sorted(zip(chunks_for_movie, scores), key=lambda x: -x[1])[:5]
    return [c for c, _ in ranked]


@app.post("/movies/{movie_id}/generate-ending", response_model=GenerateResponse)
def generate_ending(movie_id: str, body: GenerateRequest):
    """Get top 3 similar chunks, call Gemini, return 3 alternate ending options. Use chunk_index (0-4) or chunk_id."""
    if body.chunk_index is not None and 0 <= body.chunk_index <= 4:
        # Use index into top 5 chunks for this movie
        if client is None:
            top5 = _get_top5_for_movie(movie_id)
        else:
            query_vec = model.encode(FIXED_QUERY, normalize_embeddings=True).tolist()
            movie_filter = Filter().must(Field("movie_id").eq(movie_id))
            results = client.search(COLLECTION, query=query_vec, top_k=5, filter=movie_filter, with_payload=True)
            top5 = [{"chunk_id": r.id, "text": r.payload["text"]} for r in results]
        if not top5:
            raise HTTPException(status_code=404, detail=f"No chunks found for movie_id={movie_id}")
        if body.chunk_index >= len(top5):
            raise HTTPException(status_code=404, detail=f"chunk_index {body.chunk_index} out of range (have {len(top5)} chunks)")
        chunk = top5[body.chunk_index]
    elif body.chunk_id is not None:
        # Use explicit chunk_id
        if client is None:
            movie_chunk_ids = {c["chunk_id"] for c in _chunks_for_movie(movie_id)}
            chunk = next((c for c in mock_chunks if c["chunk_id"] == body.chunk_id and c["chunk_id"] in movie_chunk_ids), None)
        else:
            try:
                _vector, payload = client.get(COLLECTION, id=body.chunk_id)
            except Exception as exc:
                raise HTTPException(status_code=404, detail=f"chunk_id {body.chunk_id} not found: {exc}")
            if payload is None or payload.get("movie_id") != movie_id:
                raise HTTPException(status_code=404, detail=f"chunk_id {body.chunk_id} not found for movie_id={movie_id}")
            chunk = {"chunk_id": body.chunk_id, "text": payload["text"]}
    else:
        raise HTTPException(status_code=422, detail="Provide chunk_id or chunk_index (0-4)")

    if chunk is None:
        raise HTTPException(status_code=404, detail=f"chunk_id {body.chunk_id} not found for movie_id={movie_id}")

    # Get top 3 similar chunks (mock or Actian)
    if client is None:
        top3 = _get_top_3_chunks(movie_id, chunk)
    else:
        query_vec = model.encode(chunk["text"], normalize_embeddings=True).tolist()
        movie_filter = Filter().must(Field("movie_id").eq(movie_id))
        results = client.search(COLLECTION, query=query_vec, top_k=3, filter=movie_filter, with_payload=True)
        top3 = [{"chunk_id": r.id, "text": r.payload["text"]} for r in results]

    evidence_chunks = [{"chunk_id": c["chunk_id"], "text": c["text"]} for c in top3]
    alternate_endings = _call_gemini_for_endings(top3)

    return GenerateResponse(evidence_chunks=evidence_chunks, alternate_endings=alternate_endings)
