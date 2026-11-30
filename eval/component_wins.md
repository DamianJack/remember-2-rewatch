# Where each component wins

Measured on `eval/test_set_ours.json` (100 hand-labelled questions) with `search/pipeline.py`
(BM25 + whole-plot dense, RRF 2:1, ms-marco MiniLM reranker on the top 30).

Numbers are the right movie's rank in each component's own list ("–" = not in that component's top 100).
**Bold** = the component that made the difference.

## Examples

| component | qid | type | movie | BM25 | dense | fusion | reranker (final) |
|---|---|---|---|---|---|---|---|
| BM25 | q049 | word | The Pursuit of Happyness | **1** | 32 | 1 | 1 |
| BM25 | q046 | word | Infernal Affairs II | **1** | – | 10 | 1 |
| BM25 | q040 | word | Train to Busan | **1** | – | 3 | 1 |
| BM25 | q100 | word | One Flew Over the Cuckoo's Nest | **1** | 23 | 1 | 1 |
| BM25 | q007 | judge | The Shawshank Redemption | **1** | – | 4 | 1 |
| dense | q021 | judge | The Change-Up | 17 | **1** | 3 | 1 |
| dense | q086 | meaning | Drunken Master | 4 | **1** | 1 | 1 |
| dense | q066 | judge | Dangal | 7 | **1** | 2 | 1 |
| dense | q077 | meaning | Rush Hour | 2 | **1** | 1 | 1 |
| dense | q084 | judge | Hachikō Monogatari (1987) | 2 | **1** | 1 | 1 |
| fusion | q053 | meaning | Green Book | 9 | 6 | **2** | 1 |
| fusion | q062 | meaning | Memories of Murder | 2 | 3 | **1** | 1 |
| fusion | q013 | judge | Kung Fu Hustle | 5 | 8 | **3** | 1 |
| reranker | q092 | meaning | Forrest Gump | 96 | 28 | 25 | **1** |
| reranker | q093 | judge | Forrest Gump | 2 | – | 5 | **1** |
| reranker | q075 | judge | Shinjuku Incident | 6 | – | 16 | **1** |
| reranker | q016 | judge | Zootopia | 1 | 55 | 3 | **1** |
| reranker | q096 | judge | Titanic | 1 | – | 2 | **1** |

**How to read it:**
- **BM25 wins:** exact names and words. BM25 has it 1st, dense far behind or not at all.
- **Dense wins:** the story in other words. Dense has it 1st, BM25 lower (clearest: *The Change-Up*, BM25 17 → dense 1).
- **Fusion wins:** neither search alone has it high, but RRF combines them into a better rank (*Green Book*: 9 and 6 → 2).
- **Reranker wins:** the reranker moves the right movie up to 1st (clearest: *Forrest Gump* q092, fusion 25 → 1).

## Latency

Budget: **under 500 ms per search** on a laptop (Apple M-series, `mps`).

Measured median over the 100 questions:

| step | median ms |
|---|---|
| BM25 | 2 |
| dense | 27 |
| fusion | 0 |
| reranker | 241 |
| **total** | **271** |

The reranker is most of the time, which is why it only reads the top 30.
Bigger rerankers we tested broke the budget: bge-reranker-base ~1.7 s, mxbai-rerank-xsmall ~2.5 s per search.

## Overall (same test set)

| | top 10 | 1st | MRR |
|---|---|---|---|
| full pipeline | 0.80 | 0.68 | 0.72 |

Reproduce: `python tools/component_wins.py eval/test_set_ours.json` and `python search/pipeline.py --eval eval/test_set_ours.json`.