"""
The web API for the hybrid movie search (BM25 -> dense -> fusion -> reranker).
It wraps HybridSearch from search/pipeline.py, so the search itself lives in ONE place.

Run from the main project folder:
    uvicorn api.main:app --reload
Then open http://127.0.0.1:8000/docs to try it in the browser.

Endpoints:
    GET  /health              is it up, how many movies, which reranker
    GET  /search?q=...&k=10   top k movies for a question, with every part's score and timing
    POST /search              same, with a JSON body {"query": "...", "k": 10}
    GET  /movies/{id}         one movie's full details
    GET  /dataset             download the indexed movie dataset (data/movies.parquet)
"""
import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from api.schemas import Health, Movie, SearchResponse

# pipeline.py uses paths like "data/movies.parquet", so work from the main project folder
ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT / "search"))
sys.path.insert(0, str(ROOT / "cleaning"))
from common import MOVIES_PARQUET  # noqa: E402  (the same file the search index is built from)

MAX_K = 30   # the reranker only reads a shortlist of 30, so we can't return more than that

engine = None      # loaded once at start-up (the models take a while)
by_id = {}         # movie id -> movie, for /movies/{id}


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine, by_id
    from pipeline import HybridSearch   # imported here so the heavy models load only on start-up
    engine = HybridSearch()
    by_id = {str(m["id"]): m for m in engine.movies}
    yield


app = FastAPI(title="remember-2-rewatch", version="0.1.0",
              description="Find a movie from what you remember about it.", lifespan=lifespan)

# Let a web page on another address (the front end) call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("ALLOWED_ORIGINS", "*").split(","),
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def _reranker_name():
    from pipeline import RERANKER
    return RERANKER


def _run_search(query: str, k: int) -> SearchResponse:
    query = query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="The question is empty.")
    results, times = engine.search(query, k=k)
    hits = []
    for r, x in enumerate(results, 1):
        s = x["scores"]
        hits.append({
            "rank": r, "id": str(x["id"]), "title": x["title"], "year": x["year"],
            "scores": {
                "bm25": {"score": s["bm25"], "rank": s["bm25_place"]},
                "dense": {"score": s["dense"], "rank": s["dense_place"]},
                "fusion": {"score": s["fusion"], "rank": s["fusion_place"]},
                "rerank": {"score": s["rerank"], "rank": r},
            },
        })
    return SearchResponse(query=query, reranker=_reranker_name(), results=hits, timings=times)


# ---------- endpoints ----------
@app.get("/health", response_model=Health)
def health():
    return Health(status="ok", movies=len(engine.movies), reranker=_reranker_name())


@app.get("/search", response_model=SearchResponse)
def search_get(q: str = Query(..., min_length=1, max_length=2000, description="What you remember"),
               k: int = Query(10, ge=1, le=MAX_K, description="How many movies to return")):
    return _run_search(q, k)


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    k: int = Field(10, ge=1, le=MAX_K)


@app.post("/search", response_model=SearchResponse)
def search_post(body: SearchRequest):
    return _run_search(body.query, body.k)


@app.get("/movies/{movie_id}", response_model=Movie)
def get_movie(movie_id: str):
    m = by_id.get(movie_id)
    if m is None:
        raise HTTPException(status_code=404, detail=f"No movie with id {movie_id}")
    return Movie(**{**m, "id": str(m["id"])})


@app.get("/dataset", response_class=FileResponse)
def download_dataset():
    """The exact movie file the search index is built from (Parquet, zstd)."""
    return FileResponse(MOVIES_PARQUET, media_type="application/vnd.apache.parquet",
                        filename="movies.parquet")
