"""
Find questions where each part of the search wins, and measure the latency.

  BM25 wins:     BM25 has the right movie in its top 3, dense doesn't (or much lower)
  Dense wins:    dense ranks the right movie at least 10 places higher than BM25 (or BM25 misses it)
  Reranker wins: the reranker moves the right movie UP to 1st (from fusion place 3 or lower)

Writes eval/component_wins.md (a table for the README) and prints it.
Doesn't change anything else. Uses search/pipeline.py exactly as it is.

Run from the main project folder:
    python tools/component_wins.py eval/test_set_ours.json
"""
import json
import sys

sys.path.insert(0, "search")
sys.path.insert(0, "cleaning")
import pipeline as P  # noqa: E402

TOP = 3          # "wins" = right movie in this part's top 3
FAR = 20         # ...and the other part has it at place 20 or lower (or not at all)
GAP = 10         # dense wins: at least this many places better than BM25
SHOW = 5         # examples per part
OUT = "eval/component_wins.md"

test_set = sys.argv[1] if len(sys.argv) > 1 else P.TEST_SET
engine = P.HybridSearch()
index_of = {m["id"]: i for i, m in enumerate(engine.movies)}

with open(test_set, encoding="utf-8") as f:
    tests = [q for q in json.load(f) if q.get("answer_ids")]

rows, times = [], {}
for n, q in enumerate(tests, 1):
    print(f"\r{n}/{len(tests)} questions", end="", flush=True)
    correct = {index_of[x] for x in q["answer_ids"] if x in index_of}
    if not correct:
        continue
    results, t = engine.search(q["query"], k=P.SHORTLIST)   # the whole shortlist, so we see where it ended
    for k_, v in t.items():
        times.setdefault(k_, []).append(v)
    hit = next((r for r in results if r["index"] in correct), None)
    s = hit["scores"] if hit else {}
    rows.append({
        "qid": q["qid"], "type": q["type"], "query": q["query"],
        "movie": engine.movies[next(iter(correct))]["title"],
        "bm25": s.get("bm25_place"), "dense": s.get("dense_place"),
        "fusion": s.get("fusion_place"),
        "final": results.index(hit) + 1 if hit else None,
    })
print()


def far(place):
    return place is None or place >= FAR


bm25_wins = [r for r in rows if r["bm25"] and r["bm25"] <= TOP and far(r["dense"])]
dense_wins = [r for r in rows if r["dense"] and (r["bm25"] is None or r["bm25"] - r["dense"] >= GAP)]
rerank_wins = [r for r in rows if r["final"] == 1 and r["fusion"] and r["fusion"] >= 3]
bm25_wins.sort(key=lambda r: -(r["dense"] or 999))                       # the clearest wins first
dense_wins.sort(key=lambda r: -((r["bm25"] or 999) - r["dense"]))
rerank_wins.sort(key=lambda r: -r["fusion"])


def place(p):
    return f"#{p}" if p else "not in top 100"


def short(text, words=18):
    w = text.split()
    return " ".join(w[:words]) + (" ..." if len(w) > words else "")


def median(v):
    v = sorted(v)
    return v[len(v) // 2]


lines = [f"# Where each component wins\n",
         f"Measured on `{test_set}` ({len(rows)} hand-labelled questions) with `search/pipeline.py`.\n"]
sections = [
    ("BM25 wins", bm25_wins, "exact words and names: BM25 has it in its top 3, dense doesn't"),
    ("Dense wins", dense_wins, f"the story in other words: dense ranks it at least {GAP} places higher than BM25"),
    ("Reranker wins", rerank_wins, "the reranker moves the right movie up to 1st"),
]
for name, group, what in sections:
    lines.append(f"\n## {name} ({len(group)} questions)\n\n{what}.\n")
    lines.append("| question | movie | BM25 | dense | fusion | final |")
    lines.append("|---|---|---|---|---|---|")
    for r in group[:SHOW]:
        lines.append(f"| {r['qid']}: {short(r['query'])} | {r['movie']} | {place(r['bm25'])} | "
                     f"{place(r['dense'])} | #{r['fusion']} | #{r['final']} |")
    if not group:
        lines.append("| (none found) | | | | | |")

lines.append("\n## Latency\n")
lines.append("Budget: **under 500 ms per search** on a laptop (Apple M-series, `mps`).\n")
lines.append(f"Measured median over {len(rows)} questions:\n")
lines.append("| step | median ms |")
lines.append("|---|---|")
for k_, v in times.items():
    lines.append(f"| {k_.replace('_ms', '')} | {median(v):.0f} |")

text = "\n".join(lines) + "\n"
with open(OUT, "w", encoding="utf-8") as f:
    f.write(text)
print(text)
print(f"Saved to {OUT}")