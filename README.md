# remember-2-rewatch
A Web App to efficiently trace movie using schematic extraction from the publicly sourced metadata

## API

```bash
uvicorn api.main:app --reload      # from the project folder; first run: python search/dense.py to build the index
```

- `GET /search?q=<what you remember>&k=10`: top k movies. Each result has a score and rank for every component (`bm25`, `dense`, `fusion`, `rerank`), and the response includes the time each step took.
- `GET /dataset`: downloads the indexed dataset.
- Example requests for the VS Code REST Client extension are in [api/requests.http](api/requests.http).

## Dataset

The indexed dataset is the file the search is built from: [`data/movies.parquet`](data/movies.parquet) (119,313 movies, Parquet with zstd compression, about 62 MB).
It merges and cleans Wikipedia plots, the CMU Movie Summary Corpus and TMDB metadata.

- Download it from the repo: https://github.com/DamianJack/remember-2-rewatch/raw/main/data/movies.parquet
- Or from the running API: `GET /dataset`
- Load it with: `pd.read_parquet("data/movies.parquet")`. `source_ids` is stored as JSON text.
