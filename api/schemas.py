"""
The shapes of what the API sends back. FastAPI uses these to check the answers
and to draw the docs page at /docs.
"""
from typing import Optional

from pydantic import BaseModel


class ComponentScore(BaseModel):
    score: Optional[float] = None   # None = this part did not find the movie in its top 100
    rank: Optional[int] = None      # the movie's place in this part's own list (1 = best)


class Scores(BaseModel):
    bm25: ComponentScore      # word match (BM25 score, higher = more shared words)
    dense: ComponentScore     # meaning match (cosine similarity, -1..1)
    fusion: ComponentScore    # RRF points from the BM25 + dense places (3:1)
    rerank: ComponentScore    # cross-encoder score; its rank is the final order


class SearchHit(BaseModel):
    rank: int
    id: str
    title: str
    year: Optional[int] = None
    scores: Scores


class Timings(BaseModel):
    bm25_ms: float
    dense_ms: float
    fusion_ms: float
    rerank_ms: float
    total_ms: float


class SearchResponse(BaseModel):
    query: str
    reranker: str
    results: list[SearchHit]
    timings: Timings


class Movie(BaseModel):
    id: str
    title: str
    year: Optional[int] = None
    other_titles: list[str] = []
    genres: list[str] = []
    keywords: list[str] = []
    tagline: Optional[str] = None
    tmdb_overview: Optional[str] = None
    cmu_plot: Optional[str] = None
    wiki_plot: Optional[str] = None


class Health(BaseModel):
    status: str
    movies: int
    reranker: str
